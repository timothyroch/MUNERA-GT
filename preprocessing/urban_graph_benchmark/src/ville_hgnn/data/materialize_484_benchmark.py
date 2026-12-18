"""
Materialize Benchmark 1 on the exact Claudia / UGNN V2 484-tract cohort.

This module creates ``mtl_311_water_484_v0`` as an audited derivative of the
frozen ``mtl_311_water_v0`` benchmark. It does not rebuild the raw 311 dataset,
rerun the grid-to-tract spatial assignment, recompute SVI, impute values,
standardize features, or fit a model.

The core operation is an exact semi-join of the frozen parent artifacts to the
canonical 484-tract cohort on ``zone_id``. Parent values and dtypes are preserved
for every retained source column. New cohort-order metadata and release audits
are added in the isolated 484 output tree.

Intended repository path
------------------------

    urban_graph_benchmark/src/ville_hgnn/data/materialize_484_benchmark.py

Typical use from a thin CLI wrapper
-----------------------------------

    from ville_hgnn.data.materialize_484_benchmark import (
        materialization_brief,
        run_materialize_484_benchmark,
    )

    result = run_materialize_484_benchmark(
        config_path="urban_graph_benchmark/configs/mtl_311_water_484_v0.yaml",
    )
    print(materialization_brief(result))

Contract
-------------------

* Exact membership comes from ``claudia_city_montreal_484_cohort.parquet``.
* Geometry validates membership and positions; geometry never redefines the ID set.
* The original 540 output tree is read-only.
* Temporal, random-debug, and spatial-block parity assignments are filtered from
  the parent split table without regeneration.
* Parent magnitude-class columns, when present, are retained only as inherited
  parity columns. Cohort-native thresholds are deliberately deferred to the
  later split-building phase.
* Native-484 spatial-block sensitivity assignments are also deferred.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

try:
    import pandas as pd
except ImportError as exc:  # pragma: no cover - environment failure
    pd = None  # type: ignore[assignment]
    _PANDAS_IMPORT_ERROR = exc
else:
    _PANDAS_IMPORT_ERROR = None

try:
    import geopandas as gpd
except ImportError as exc:  # pragma: no cover - environment failure
    gpd = None  # type: ignore[assignment]
    _GEOPANDAS_IMPORT_ERROR = exc
else:
    _GEOPANDAS_IMPORT_ERROR = None

try:  # Optional: only required for the cohort-position map.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover - optional plotting dependency
    plt = None  # type: ignore[assignment]

from ville_hgnn.utils.io import (
    config_hash,
    file_hash,
    load_config,
    load_json,
    to_jsonable,
    write_json,
    write_markdown,
)
from ville_hgnn.utils.paths import find_repo_root, get_nested, resolve_path


SCRIPT_NAME = "materialize_484_benchmark.py"
SCRIPT_VERSION = "1.0.0"
SCHEMA_VERSION = "1.0"
EXPECTED_BENCHMARK_ID = "mtl_311_water_484_v0"
DEFAULT_CONFIG_PATH = "urban_graph_benchmark/configs/mtl_311_water_484_v0.yaml"

ZONE_COL = "zone_id"
PERIOD_COL = "period_month"
COHORT_INDEX_COL = "benchmark_tract_index"
KEY_COLUMNS = (ZONE_COL, PERIOD_COL)
CANONICAL_ZONE_ID_PATTERN = re.compile(r"\d{7}\.\d{2}\Z")

PRIMARY_PARENT_TABLE_KEYS = (
    "tract_month_panel",
    "tract_static_features",
    "target_water_drainage",
    "split_assignments",
)

PARENT_LINEAGE_KEYS = (
    "dataset_validation",
    "dataset_report",
    "feature_dictionary",
    "missingness_report",
    "spatial_join_audit",
    "provenance",
)

SPLIT_COLUMNS = (
    "temporal_split",
    "random_debug_split",
    "spatial_block_split",
)


class MaterializationError(RuntimeError):
    """Raised when the exact 484-tract materialization contract is violated."""


@dataclass(frozen=True)
class ResolvedInputs:
    """Resolved input paths required by the materializer."""

    config_path: Path
    parent_config: Path
    parent_output_root: Path
    parent_tract_month_panel: Path
    parent_tract_static_features: Path
    parent_target_water_drainage: Path
    parent_split_assignments: Path
    parent_dataset_validation: Path
    parent_dataset_report: Path
    parent_feature_dictionary: Path
    parent_missingness_report: Path
    parent_spatial_join_audit: Path
    parent_provenance: Path
    cohort_table: Path
    cohort_crosswalk: Path
    cohort_geometry: Path
    cohort_schema: Path | None
    cohort_audit: Path | None
    universe_geometry: Path | None
    excluded_geometry: Path | None

    def parent_artifact_paths(self) -> dict[str, Path]:
        return {
            "parent_config": self.parent_config,
            "tract_month_panel": self.parent_tract_month_panel,
            "tract_static_features": self.parent_tract_static_features,
            "target_water_drainage": self.parent_target_water_drainage,
            "split_assignments": self.parent_split_assignments,
            "dataset_validation": self.parent_dataset_validation,
            "dataset_report": self.parent_dataset_report,
            "feature_dictionary": self.parent_feature_dictionary,
            "missingness_report": self.parent_missingness_report,
            "spatial_join_audit": self.parent_spatial_join_audit,
            "provenance": self.parent_provenance,
        }

    def cohort_artifact_paths(self) -> dict[str, Path]:
        paths: dict[str, Path] = {
            "cohort_table": self.cohort_table,
            "cohort_crosswalk": self.cohort_crosswalk,
            "cohort_geometry": self.cohort_geometry,
        }
        if self.cohort_schema is not None:
            paths["cohort_schema"] = self.cohort_schema
        if self.cohort_audit is not None:
            paths["cohort_audit"] = self.cohort_audit
        if self.universe_geometry is not None:
            paths["universe_geometry"] = self.universe_geometry
        if self.excluded_geometry is not None:
            paths["excluded_geometry"] = self.excluded_geometry
        return paths


@dataclass(frozen=True)
class MaterializationOutputs:
    """Durable output paths for the 484 benchmark dataset release."""

    output_root: Path
    tract_month_panel: Path
    tract_static_features: Path
    target_water_drainage: Path
    split_assignments: Path
    split_metadata: Path
    split_validation: Path
    split_report: Path
    dataset_validation: Path
    dataset_report: Path
    feature_dictionary: Path
    missingness_report: Path
    spatial_join_audit: Path
    cohort_filter_audit: Path
    cohort_manifest: Path
    geography_alignment_audit: Path
    geography_alignment_by_tract: Path
    provenance: Path
    input_inventory_json: Path
    input_inventory_report: Path
    parent_integrity_manifest: Path
    release_manifest: Path
    cohort_position_map: Path | None

    def files(self) -> dict[str, Path]:
        values = {
            "tract_month_panel": self.tract_month_panel,
            "tract_static_features": self.tract_static_features,
            "target_water_drainage": self.target_water_drainage,
            "split_assignments": self.split_assignments,
            "split_metadata": self.split_metadata,
            "split_validation": self.split_validation,
            "split_report": self.split_report,
            "dataset_validation": self.dataset_validation,
            "dataset_report": self.dataset_report,
            "feature_dictionary": self.feature_dictionary,
            "missingness_report": self.missingness_report,
            "spatial_join_audit": self.spatial_join_audit,
            "cohort_filter_audit": self.cohort_filter_audit,
            "cohort_manifest": self.cohort_manifest,
            "geography_alignment_audit": self.geography_alignment_audit,
            "geography_alignment_by_tract": self.geography_alignment_by_tract,
            "provenance": self.provenance,
            "input_inventory_json": self.input_inventory_json,
            "input_inventory_report": self.input_inventory_report,
            "parent_integrity_manifest": self.parent_integrity_manifest,
            "release_manifest": self.release_manifest,
        }
        if self.cohort_position_map is not None:
            values["cohort_position_map"] = self.cohort_position_map
        return values

    def to_dict(self) -> dict[str, str]:
        return {key: str(value) for key, value in self.files().items()}


@dataclass(frozen=True)
class Check:
    """Serializable validation check."""

    name: str
    passed: bool
    severity: str = "error"
    details: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": bool(self.passed),
            "severity": self.severity,
            "details": to_jsonable(self.details),
        }


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def utc_now_iso() -> str:
    """Return the current UTC time in ISO-8601 format."""

    return datetime.now(timezone.utc).isoformat()


def require_runtime_dependencies() -> None:
    """Fail clearly when dataframe/geospatial dependencies are unavailable."""

    if pd is None:
        raise MaterializationError(
            "pandas and a Parquet engine are required to materialize the 484 benchmark."
        ) from _PANDAS_IMPORT_ERROR
    if gpd is None:
        raise MaterializationError(
            "geopandas, pyarrow, and shapely are required to validate the 484 geometry."
        ) from _GEOPANDAS_IMPORT_ERROR


def _as_bool(value: Any) -> bool:
    """Parse common serialized boolean values without relying on Python truthiness."""

    if isinstance(value, bool):
        return value
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip().casefold() in {
        "1",
        "true",
        "yes",
        "y",
        "enabled",
        "included",
    }


def _resolve_required(
    value: Any,
    *,
    repo_root: Path,
    label: str,
    require_exists: bool = True,
) -> Path:
    """Resolve a required repository-relative path and optionally require existence."""

    resolved = resolve_path(value, repo_root=repo_root, allow_unresolved=False)
    if resolved is None:  # Defensive; allow_unresolved=False should already fail.
        raise MaterializationError(f"Could not resolve required path for {label}: {value!r}")
    if require_exists and not resolved.exists():
        raise MaterializationError(f"Required {label} does not exist: {resolved}")
    return resolved


def _resolve_optional(value: Any, *, repo_root: Path) -> Path | None:
    resolved = resolve_path(value, repo_root=repo_root, allow_unresolved=True)
    if resolved is None or not resolved.exists():
        return None
    return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    """Return whether ``path`` is inside or equal to ``root`` after resolution."""

    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
        return True
    except ValueError:
        return False


def _assert_path_inside(path: Path, root: Path, *, label: str) -> None:
    if not _is_relative_to(path, root):
        raise MaterializationError(
            f"{label} must be inside the allowed 484 output root. "
            f"Path={path}; allowed_root={root}"
        )


def _assert_path_outside(path: Path, protected_root: Path, *, label: str) -> None:
    if _is_relative_to(path, protected_root) or _is_relative_to(protected_root, path):
        raise MaterializationError(
            f"{label} collides with the protected 540 output tree. "
            f"Path={path}; protected_root={protected_root}"
        )


def _safe_column_name_lookup(columns: Iterable[str]) -> dict[str, str]:
    return {str(column).casefold(): str(column) for column in columns}


def choose_column(
    columns: Iterable[str],
    candidates: Sequence[str],
    *,
    label: str,
    required: bool = True,
) -> str | None:
    lookup = _safe_column_name_lookup(columns)
    for candidate in candidates:
        match = lookup.get(candidate.casefold())
        if match is not None:
            return match
    if required:
        raise MaterializationError(
            f"Could not find {label}. Tried {list(candidates)}; "
            f"available columns={list(columns)}"
        )
    return None


def ensure_unique_columns(frame: pd.DataFrame, *, label: str) -> None:
    duplicates = frame.columns[frame.columns.duplicated()].astype(str).tolist()
    if duplicates:
        raise MaterializationError(f"{label} contains duplicate columns: {duplicates[:20]}")


def read_table(path: Path) -> pd.DataFrame:
    """Read a Parquet or CSV table and reject duplicate column names."""

    if not path.exists():
        raise MaterializationError(f"Input table not found: {path}")
    suffix = path.suffix.casefold()
    if suffix in {".parquet", ".pq"}:
        frame = pd.read_parquet(path)
    elif suffix == ".csv":
        frame = pd.read_csv(path, low_memory=False)
    else:
        raise MaterializationError(f"Unsupported input table format: {path}")
    frame.columns = [str(column) for column in frame.columns]
    ensure_unique_columns(frame, label=str(path))
    return frame


def _atomic_write_dataframe(frame: pd.DataFrame, path: Path) -> None:
    """Atomically write a CSV or Parquet dataframe."""

    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.casefold()
    temporary = path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")
    try:
        if suffix in {".parquet", ".pq"}:
            frame.to_parquet(temporary, index=False)
        elif suffix == ".csv":
            frame.to_csv(temporary, index=False)
        else:
            raise MaterializationError(f"Unsupported output table format: {path}")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _atomic_copy(source: Path, destination: Path) -> None:
    """Copy a file through a temporary sibling and atomically replace destination."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.tmp")
    try:
        shutil.copyfile(source, temporary)
        os.replace(temporary, destination)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def _git_commit_hash(repo_root: Path) -> str | None:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=repo_root,
            check=True,
            text=True,
            capture_output=True,
        )
    except Exception:
        return None
    value = completed.stdout.strip()
    return value or None


def _environment_payload() -> dict[str, Any]:
    payload = {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "pandas_version": getattr(pd, "__version__", None),
        "geopandas_version": getattr(gpd, "__version__", None),
    }
    try:
        import pyarrow  # type: ignore

        payload["pyarrow_version"] = pyarrow.__version__
    except Exception:
        payload["pyarrow_version"] = None
    return payload


def _hash_id_set(values: Iterable[str]) -> str:
    payload = "\n".join(sorted(set(str(value) for value in values))) + "\n"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _hash_geometry_wkb(geometry: Any) -> str | None:
    if geometry is None:
        return None
    try:
        if geometry.is_empty:
            return None
    except Exception:
        pass
    return hashlib.sha256(bytes(geometry.wkb)).hexdigest()


def _tree_snapshot(root: Path) -> dict[str, dict[str, int]]:
    """Capture inexpensive file-tree metadata to detect accidental parent writes."""

    if not root.exists():
        raise MaterializationError(f"Protected parent output root does not exist: {root}")
    snapshot: dict[str, dict[str, int]] = {}
    for path in sorted(root.rglob("*"), key=lambda item: str(item)):
        if not path.is_file():
            continue
        stat = path.stat()
        snapshot[str(path.relative_to(root))] = {
            "size_bytes": int(stat.st_size),
            "mtime_ns": int(stat.st_mtime_ns),
        }
    return snapshot


def _compare_tree_snapshots(
    before: Mapping[str, Mapping[str, int]],
    after: Mapping[str, Mapping[str, int]],
) -> dict[str, Any]:
    before_keys = set(before)
    after_keys = set(after)
    added = sorted(after_keys - before_keys)
    removed = sorted(before_keys - after_keys)
    modified = sorted(
        key for key in before_keys & after_keys if dict(before[key]) != dict(after[key])
    )
    return {
        "added_files": added,
        "removed_files": removed,
        "modified_files": modified,
        "change_count": len(added) + len(removed) + len(modified),
    }


def _canonical_zone_id(value: Any, *, label: str) -> str:
    """Validate an already canonical opaque tract ID without float conversion."""

    if value is None:
        raise MaterializationError(f"{label} contains a missing zone_id.")
    try:
        if pd.isna(value):
            raise MaterializationError(f"{label} contains a missing zone_id.")
    except (TypeError, ValueError):
        pass

    # The release contract deliberately rejects numeric IDs, even when a numeric
    # rendering looks recoverable, because decimal tract IDs can be corrupted by
    # upstream float conversion.
    if not isinstance(value, str):
        raise MaterializationError(
            f"{label} zone_id values must be opaque strings; observed "
            f"{type(value).__name__} value {value!r}."
        )

    text = value.strip()
    if not CANONICAL_ZONE_ID_PATTERN.fullmatch(text):
        raise MaterializationError(
            f"{label} contains noncanonical zone_id {value!r}; expected seven digits "
            "plus two decimals, for example '4620001.00'."
        )
    return text


def normalize_zone_id_column(
    frame: pd.DataFrame,
    *,
    label: str,
    id_column: str = ZONE_COL,
    preserve_dtype: bool = False,
) -> pd.DataFrame:
    """Validate canonical opaque IDs and optionally preserve the source dtype.

    Cohort contract tables are normalized to pandas ``string`` for deterministic
    joins. Frozen parent benchmark tables use ``preserve_dtype=True`` so their
    retained columns remain byte-semantically faithful to the parent schema.
    """

    if id_column not in frame.columns:
        raise MaterializationError(f"{label} is missing required ID column {id_column!r}.")
    canonical = frame[id_column].map(
        lambda value: _canonical_zone_id(value, label=label)
    )
    out = frame.copy()
    if preserve_dtype:
        original_text = frame[id_column].map(lambda value: str(value).strip())
        if not original_text.eq(canonical).all():
            raise MaterializationError(
                f"{label} contains IDs that would require normalization; frozen parent "
                "identifiers must already be canonical."
            )
    else:
        out[id_column] = canonical.astype("string")
    return out


def normalize_period_column(
    frame: pd.DataFrame,
    *,
    label: str,
    preserve_dtype: bool = False,
) -> pd.DataFrame:
    """Validate canonical YYYY-MM periods and optionally preserve source dtype."""

    if PERIOD_COL not in frame.columns:
        raise MaterializationError(f"{label} is missing required column {PERIOD_COL!r}.")
    text = frame[PERIOD_COL].map(lambda value: str(value).strip()).astype("string")
    parsed = pd.to_datetime(text, format="%Y-%m", errors="coerce")
    if parsed.isna().any():
        bad = text[parsed.isna()].drop_duplicates().head(20).tolist()
        raise MaterializationError(f"{label} has invalid period_month values: {bad}")
    canonical = parsed.dt.to_period("M").astype(str)
    mismatch = text.astype(str) != canonical.astype(str)
    if mismatch.any():
        bad = text[mismatch].drop_duplicates().head(20).tolist()
        raise MaterializationError(
            f"{label} period_month values are parseable but noncanonical: {bad}"
        )
    out = frame.copy()
    if not preserve_dtype:
        out[PERIOD_COL] = text.astype("string")
    return out


def ensure_unique_keys(frame: pd.DataFrame, keys: Sequence[str], *, label: str) -> None:
    missing = [key for key in keys if key not in frame.columns]
    if missing:
        raise MaterializationError(f"{label} is missing key columns: {missing}")
    duplicates = int(frame.duplicated(list(keys)).sum())
    if duplicates:
        examples = (
            frame.loc[frame.duplicated(list(keys), keep=False), list(keys)]
            .head(20)
            .to_dict(orient="records")
        )
        raise MaterializationError(
            f"{label} has {duplicates} duplicate rows for keys {list(keys)}. "
            f"Examples: {examples}"
        )


def _frame_shape_summary(frame: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "rows": int(len(frame)),
        "columns": int(len(frame.columns)),
    }
    if ZONE_COL in frame.columns:
        summary["unique_tracts"] = int(frame[ZONE_COL].nunique(dropna=False))
    if PERIOD_COL in frame.columns:
        summary["unique_months"] = int(frame[PERIOD_COL].nunique(dropna=False))
        periods = sorted(frame[PERIOD_COL].astype(str).unique().tolist())
        summary["period_month_min"] = periods[0] if periods else None
        summary["period_month_max"] = periods[-1] if periods else None
    return summary


def _validate_expected_shape(
    frame: pd.DataFrame,
    expected: Mapping[str, Any],
    *,
    label: str,
) -> None:
    observed = _frame_shape_summary(frame)
    for key in ("rows", "unique_tracts", "unique_months"):
        if key in expected and expected[key] is not None:
            if int(observed.get(key, -1)) != int(expected[key]):
                raise MaterializationError(
                    f"{label} shape mismatch for {key}: expected {expected[key]}, "
                    f"observed {observed.get(key)}. Full observed={observed}"
                )


def _assert_exact_parent_projection(
    parent: pd.DataFrame,
    derived: pd.DataFrame,
    *,
    keys: Sequence[str],
    added_columns: Sequence[str],
    label: str,
) -> None:
    """Prove retained parent columns and dtypes are unchanged after filtering."""

    source_columns = [column for column in parent.columns if column not in added_columns]
    missing = [column for column in source_columns if column not in derived.columns]
    if missing:
        raise MaterializationError(f"{label} derived table lost parent columns: {missing}")

    parent_subset = parent[parent[ZONE_COL].isin(set(derived[ZONE_COL].astype(str)))].copy()
    parent_subset = parent_subset.sort_values(list(keys), kind="stable").reset_index(drop=True)
    derived_subset = derived[source_columns].sort_values(list(keys), kind="stable").reset_index(drop=True)

    try:
        pd.testing.assert_frame_equal(
            parent_subset[source_columns],
            derived_subset[source_columns],
            check_dtype=True,
            check_exact=True,
            check_like=False,
        )
    except AssertionError as exc:
        raise MaterializationError(
            f"{label} is not an exact value/dtype projection of the parent table: {exc}"
        ) from exc


# ---------------------------------------------------------------------------
# Configuration and path resolution
# ---------------------------------------------------------------------------


def _resolve_inputs(config: Mapping[str, Any], repo_root: Path, config_path: Path) -> ResolvedInputs:
    parent_inputs = get_nested(config, ["materialization", "parent_inputs"], default={})
    if not isinstance(parent_inputs, Mapping):
        raise MaterializationError("materialization.parent_inputs must be a mapping.")

    cohort_artifacts = get_nested(config, ["cohort", "artifacts"], default={})
    if not isinstance(cohort_artifacts, Mapping):
        raise MaterializationError("cohort.artifacts must be a mapping.")

    parent_config_value = get_nested(
        config,
        ["benchmark_lineage", "parent_config_path"],
        default=get_nested(config, ["inputs", "parent_benchmark", "config_path"]),
    )
    parent_root_value = get_nested(
        config,
        ["benchmark_lineage", "parent_output_root"],
        default=get_nested(config, ["inputs", "parent_benchmark", "output_root"]),
    )

    return ResolvedInputs(
        config_path=config_path,
        parent_config=_resolve_required(
            parent_config_value,
            repo_root=repo_root,
            label="parent benchmark config",
        ),
        parent_output_root=_resolve_required(
            parent_root_value,
            repo_root=repo_root,
            label="parent output root",
        ),
        parent_tract_month_panel=_resolve_required(
            parent_inputs.get("tract_month_panel"),
            repo_root=repo_root,
            label="parent tract_month_panel",
        ),
        parent_tract_static_features=_resolve_required(
            parent_inputs.get("tract_static_features"),
            repo_root=repo_root,
            label="parent tract_static_features",
        ),
        parent_target_water_drainage=_resolve_required(
            parent_inputs.get("target_water_drainage"),
            repo_root=repo_root,
            label="parent target_water_drainage",
        ),
        parent_split_assignments=_resolve_required(
            parent_inputs.get("split_assignments"),
            repo_root=repo_root,
            label="parent split_assignments",
        ),
        parent_dataset_validation=_resolve_required(
            parent_inputs.get("dataset_validation"),
            repo_root=repo_root,
            label="parent dataset_validation",
        ),
        parent_dataset_report=_resolve_required(
            parent_inputs.get("dataset_report"),
            repo_root=repo_root,
            label="parent dataset_report",
        ),
        parent_feature_dictionary=_resolve_required(
            parent_inputs.get("feature_dictionary"),
            repo_root=repo_root,
            label="parent feature_dictionary",
        ),
        parent_missingness_report=_resolve_required(
            parent_inputs.get("missingness_report"),
            repo_root=repo_root,
            label="parent missingness_report",
        ),
        parent_spatial_join_audit=_resolve_required(
            parent_inputs.get("spatial_join_audit"),
            repo_root=repo_root,
            label="parent spatial_join_audit",
        ),
        parent_provenance=_resolve_required(
            parent_inputs.get("provenance"),
            repo_root=repo_root,
            label="parent provenance",
        ),
        cohort_table=_resolve_required(
            cohort_artifacts.get(
                "cohort_table",
                get_nested(config, ["inputs", "cohort_membership", "path"]),
            ),
            repo_root=repo_root,
            label="484 cohort table",
        ),
        cohort_crosswalk=_resolve_required(
            cohort_artifacts.get(
                "crosswalk_540_to_484",
                get_nested(config, ["inputs", "cohort_crosswalk", "path"]),
            ),
            repo_root=repo_root,
            label="540-to-484 cohort crosswalk",
        ),
        cohort_geometry=_resolve_required(
            cohort_artifacts.get(
                "cohort_geometry",
                get_nested(config, ["inputs", "cohort_geometry", "path"]),
            ),
            repo_root=repo_root,
            label="484 cohort geometry",
        ),
        cohort_schema=_resolve_optional(cohort_artifacts.get("schema"), repo_root=repo_root),
        cohort_audit=_resolve_optional(cohort_artifacts.get("audit"), repo_root=repo_root),
        universe_geometry=_resolve_optional(
            cohort_artifacts.get("universe_540_geometry"), repo_root=repo_root
        ),
        excluded_geometry=_resolve_optional(
            cohort_artifacts.get("excluded_56_geometry"), repo_root=repo_root
        ),
    )


def _resolve_outputs(config: Mapping[str, Any], repo_root: Path) -> MaterializationOutputs:
    output_root = _resolve_required(
        get_nested(config, ["paths", "output_root"]),
        repo_root=repo_root,
        label="484 output root",
        require_exists=False,
    )
    expected = get_nested(config, ["paths", "expected_output_files"], default={})
    split_planned = get_nested(config, ["splits", "split_artifacts_planned"], default={})
    if not isinstance(expected, Mapping):
        raise MaterializationError("paths.expected_output_files must be a mapping.")
    if not isinstance(split_planned, Mapping):
        raise MaterializationError("splits.split_artifacts_planned must be a mapping.")

    def output_file(key: str) -> Path:
        return _resolve_required(
            expected.get(key),
            repo_root=repo_root,
            label=f"output {key}",
            require_exists=False,
        )

    def split_file(key: str) -> Path:
        return _resolve_required(
            split_planned.get(key),
            repo_root=repo_root,
            label=f"split output {key}",
            require_exists=False,
        )

    map_value = expected.get("cohort_position_map")
    map_path = (
        _resolve_required(
            map_value,
            repo_root=repo_root,
            label="output cohort_position_map",
            require_exists=False,
        )
        if map_value is not None
        else None
    )

    return MaterializationOutputs(
        output_root=output_root,
        tract_month_panel=output_file("tract_month_panel"),
        tract_static_features=output_file("tract_static_features"),
        target_water_drainage=output_file("target_water_drainage"),
        split_assignments=split_file("split_assignments"),
        split_metadata=split_file("split_metadata"),
        split_validation=split_file("split_validation"),
        split_report=split_file("split_report"),
        dataset_validation=output_file("dataset_validation"),
        dataset_report=output_file("dataset_report"),
        feature_dictionary=output_file("feature_dictionary"),
        missingness_report=output_file("missingness_report"),
        spatial_join_audit=output_file("spatial_join_audit"),
        cohort_filter_audit=output_file("cohort_filter_audit"),
        cohort_manifest=output_file("cohort_manifest"),
        geography_alignment_audit=output_file("geography_alignment_audit"),
        geography_alignment_by_tract=output_file("geography_alignment_by_tract"),
        provenance=output_file("provenance"),
        input_inventory_json=output_file("input_inventory_json"),
        input_inventory_report=output_file("input_inventory_report"),
        parent_integrity_manifest=output_file("parent_integrity_manifest"),
        release_manifest=output_file("release_manifest"),
        cohort_position_map=map_path,
    )


def _validate_config_and_output_guards(
    config: Mapping[str, Any],
    inputs: ResolvedInputs,
    outputs: MaterializationOutputs,
    repo_root: Path,
) -> None:
    benchmark_id = str(config.get("benchmark_id", ""))
    if benchmark_id != EXPECTED_BENCHMARK_ID:
        raise MaterializationError(
            f"This module only materializes {EXPECTED_BENCHMARK_ID!r}; "
            f"config declares {benchmark_id!r}."
        )

    configured_allowed_root = _resolve_required(
        get_nested(
            config,
            ["overwrite_protection", "allowed_output_root"],
            default=get_nested(config, ["paths", "output_root"]),
        ),
        repo_root=repo_root,
        label="allowed output root",
        require_exists=False,
    )
    configured_protected_root = _resolve_required(
        get_nested(
            config,
            ["overwrite_protection", "protected_root"],
            default=inputs.parent_output_root,
        ),
        repo_root=repo_root,
        label="protected parent root",
    )

    if outputs.output_root.resolve(strict=False) != configured_allowed_root.resolve(strict=False):
        raise MaterializationError(
            "paths.output_root and overwrite_protection.allowed_output_root disagree: "
            f"{outputs.output_root} vs {configured_allowed_root}"
        )
    if inputs.parent_output_root.resolve(strict=False) != configured_protected_root.resolve(strict=False):
        raise MaterializationError(
            "Resolved parent root and overwrite-protection root disagree: "
            f"{inputs.parent_output_root} vs {configured_protected_root}"
        )

    _assert_path_outside(outputs.output_root, inputs.parent_output_root, label="484 output root")
    for label, path in outputs.files().items():
        _assert_path_inside(path, outputs.output_root, label=label)
        _assert_path_outside(path, inputs.parent_output_root, label=label)

    forbidden_values = get_nested(config, ["paths", "forbidden_output_roots"], default=[])
    for forbidden_value in forbidden_values or []:
        forbidden = _resolve_required(
            forbidden_value,
            repo_root=repo_root,
            label="forbidden output root",
            require_exists=False,
        )
        _assert_path_outside(outputs.output_root, forbidden, label="484 output root")
        for label, path in outputs.files().items():
            _assert_path_outside(path, forbidden, label=label)

    if bool(get_nested(config, ["materialization", "raw_311_rebuild_allowed"], default=False)):
        raise MaterializationError("The 484 derivative config must forbid raw 311 reconstruction.")
    if bool(
        get_nested(config, ["materialization", "raw_spatial_assignment_rerun_allowed"], default=False)
    ):
        raise MaterializationError("The 484 derivative config must forbid spatial reassignment.")


# ---------------------------------------------------------------------------
# Cohort, parent, and geometry validation
# ---------------------------------------------------------------------------


def _load_and_validate_cohort(
    config: Mapping[str, Any],
    inputs: ResolvedInputs,
) -> tuple[pd.DataFrame, pd.DataFrame, list[str], list[str], dict[str, Any]]:
    expected_parent = int(get_nested(config, ["cohort", "expected_parent_tract_count"], default=540))
    expected_included = int(
        get_nested(config, ["cohort", "expected_included_tract_count"], default=484)
    )
    expected_excluded = int(
        get_nested(config, ["cohort", "expected_excluded_tract_count"], default=56)
    )

    cohort_raw = read_table(inputs.cohort_table)
    crosswalk_raw = read_table(inputs.cohort_crosswalk)

    required_cohort_columns = list(
        get_nested(config, ["cohort", "required_cohort_columns"], default=[ZONE_COL, COHORT_INDEX_COL])
        or []
    )
    missing_required = [column for column in required_cohort_columns if column not in cohort_raw.columns]
    if missing_required:
        raise MaterializationError(
            f"Cohort table is missing configured required columns: {missing_required}"
        )

    cohort = normalize_zone_id_column(cohort_raw, label="cohort table")
    crosswalk = normalize_zone_id_column(crosswalk_raw, label="cohort crosswalk")
    ensure_unique_keys(cohort, [ZONE_COL], label="cohort table")
    ensure_unique_keys(crosswalk, [ZONE_COL], label="cohort crosswalk")

    if len(cohort) != expected_included:
        raise MaterializationError(
            f"Expected {expected_included} cohort rows, observed {len(cohort)}."
        )
    if len(crosswalk) != expected_parent:
        raise MaterializationError(
            f"Expected {expected_parent} crosswalk rows, observed {len(crosswalk)}."
        )

    membership_col = choose_column(
        crosswalk.columns,
        [
            str(get_nested(config, ["inputs", "cohort_crosswalk", "membership_column"], default="included_in_claudia_484")),
            "included_in_claudia_484",
        ],
        label="crosswalk membership column",
    )
    included_mask = crosswalk[membership_col].map(_as_bool)
    included_ids = sorted(crosswalk.loc[included_mask, ZONE_COL].astype(str).tolist())
    excluded_ids = sorted(crosswalk.loc[~included_mask, ZONE_COL].astype(str).tolist())

    if len(included_ids) != expected_included:
        raise MaterializationError(
            f"Crosswalk should contain {expected_included} included rows; observed {len(included_ids)}."
        )
    if len(excluded_ids) != expected_excluded:
        raise MaterializationError(
            f"Crosswalk should contain {expected_excluded} excluded rows; observed {len(excluded_ids)}."
        )

    cohort_ids = set(cohort[ZONE_COL].astype(str))
    if cohort_ids != set(included_ids):
        raise MaterializationError(
            "Cohort table IDs do not exactly equal included crosswalk IDs. "
            f"Missing from cohort={sorted(set(included_ids) - cohort_ids)[:20]}; "
            f"extra in cohort={sorted(cohort_ids - set(included_ids))[:20]}"
        )

    if COHORT_INDEX_COL not in cohort.columns:
        raise MaterializationError(f"Cohort table is missing {COHORT_INDEX_COL!r}.")
    indices = pd.to_numeric(cohort[COHORT_INDEX_COL], errors="coerce")
    if indices.isna().any() or not (indices % 1 == 0).all():
        raise MaterializationError(f"{COHORT_INDEX_COL} must contain nonmissing integers.")
    indices_int = indices.astype(int)
    expected_index = list(range(expected_included))
    observed_index = sorted(indices_int.tolist())
    if observed_index != expected_index:
        raise MaterializationError(
            f"{COHORT_INDEX_COL} must be contiguous 0..{expected_included - 1}; "
            f"observed first/last={observed_index[:5]}/{observed_index[-5:]}"
        )
    if indices_int.duplicated().any():
        raise MaterializationError(f"{COHORT_INDEX_COL} contains duplicate values.")
    cohort[COHORT_INDEX_COL] = indices_int.astype("int64")
    cohort = cohort.sort_values(COHORT_INDEX_COL, kind="stable").reset_index(drop=True)

    diagnostics = {
        "expected_parent_tract_count": expected_parent,
        "expected_included_tract_count": expected_included,
        "expected_excluded_tract_count": expected_excluded,
        "crosswalk_row_count": int(len(crosswalk)),
        "cohort_row_count": int(len(cohort)),
        "included_count": len(included_ids),
        "excluded_count": len(excluded_ids),
        "included_zone_id_set_sha256": _hash_id_set(included_ids),
        "excluded_zone_id_set_sha256": _hash_id_set(excluded_ids),
        "benchmark_tract_index_min": int(cohort[COHORT_INDEX_COL].min()),
        "benchmark_tract_index_max": int(cohort[COHORT_INDEX_COL].max()),
        "benchmark_tract_index_contiguous": True,
    }
    return cohort, crosswalk, included_ids, excluded_ids, diagnostics


def _load_and_validate_parent_tables(
    config: Mapping[str, Any],
    inputs: ResolvedInputs,
    *,
    crosswalk_ids: set[str],
) -> dict[str, pd.DataFrame]:
    paths = {
        "tract_month_panel": inputs.parent_tract_month_panel,
        "tract_static_features": inputs.parent_tract_static_features,
        "target_water_drainage": inputs.parent_target_water_drainage,
        "split_assignments": inputs.parent_split_assignments,
    }
    expected_shapes = get_nested(config, ["materialization", "expected_parent_shapes"], default={})
    if not isinstance(expected_shapes, Mapping):
        raise MaterializationError("materialization.expected_parent_shapes must be a mapping.")

    tables: dict[str, pd.DataFrame] = {}
    for label, path in paths.items():
        frame = normalize_zone_id_column(
            read_table(path), label=f"parent {label}", preserve_dtype=True
        )
        if label != "tract_static_features":
            frame = normalize_period_column(
                frame, label=f"parent {label}", preserve_dtype=True
            )
            ensure_unique_keys(frame, KEY_COLUMNS, label=f"parent {label}")
        else:
            ensure_unique_keys(frame, [ZONE_COL], label=f"parent {label}")

        expected = expected_shapes.get(label, {})
        if isinstance(expected, Mapping):
            _validate_expected_shape(frame, expected, label=f"parent {label}")

        observed_ids = set(frame[ZONE_COL].astype(str))
        if observed_ids != crosswalk_ids:
            raise MaterializationError(
                f"Parent {label} tract universe does not equal the 540 crosswalk universe. "
                f"Missing={sorted(crosswalk_ids - observed_ids)[:20]}; "
                f"extra={sorted(observed_ids - crosswalk_ids)[:20]}"
            )
        tables[label] = frame

    panel_keys = set(
        zip(
            tables["tract_month_panel"][ZONE_COL].astype(str),
            tables["tract_month_panel"][PERIOD_COL].astype(str),
            strict=True,
        )
    )
    for label in ("target_water_drainage", "split_assignments"):
        keys = set(
            zip(
                tables[label][ZONE_COL].astype(str),
                tables[label][PERIOD_COL].astype(str),
                strict=True,
            )
        )
        if keys != panel_keys:
            raise MaterializationError(
                f"Parent {label} keys do not exactly match the parent panel keys. "
                f"Missing={len(panel_keys - keys)}; extra={len(keys - panel_keys)}"
            )

    return tables


def _materialize_filtered_tables(
    config: Mapping[str, Any],
    parent_tables: Mapping[str, pd.DataFrame],
    cohort: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    cohort_order = dict(
        zip(
            cohort[ZONE_COL].astype(str),
            cohort[COHORT_INDEX_COL].astype(int),
            strict=True,
        )
    )
    cohort_ids = set(cohort_order)
    expected_shapes = get_nested(config, ["materialization", "expected_derived_shapes"], default={})
    if not isinstance(expected_shapes, Mapping):
        raise MaterializationError("materialization.expected_derived_shapes must be a mapping.")

    derived: dict[str, pd.DataFrame] = {}
    for label, parent in parent_tables.items():
        filtered = parent[parent[ZONE_COL].astype(str).isin(cohort_ids)].copy()
        if COHORT_INDEX_COL in filtered.columns:
            existing = pd.to_numeric(filtered[COHORT_INDEX_COL], errors="coerce")
            expected_series = filtered[ZONE_COL].astype(str).map(cohort_order)
            mismatch = existing.isna() | existing.astype("Int64").ne(expected_series.astype("Int64"))
            if mismatch.any():
                raise MaterializationError(
                    f"Parent {label} already has {COHORT_INDEX_COL}, but values disagree "
                    "with the canonical cohort order."
                )
        else:
            filtered[COHORT_INDEX_COL] = filtered[ZONE_COL].astype(str).map(cohort_order).astype("int64")

        if label == "tract_static_features":
            sort_keys = [COHORT_INDEX_COL]
            exact_keys = [ZONE_COL]
        else:
            sort_keys = [COHORT_INDEX_COL, PERIOD_COL]
            exact_keys = list(KEY_COLUMNS)

        filtered = filtered.sort_values(sort_keys, kind="stable").reset_index(drop=True)
        _assert_exact_parent_projection(
            parent,
            filtered,
            keys=exact_keys,
            added_columns=[COHORT_INDEX_COL],
            label=label,
        )

        expected = expected_shapes.get(label, {})
        if isinstance(expected, Mapping):
            _validate_expected_shape(filtered, expected, label=f"derived {label}")
        derived[label] = filtered

    panel = derived["tract_month_panel"]
    expected_tracts = int(get_nested(config, ["panel", "expected_tract_count"], default=484))
    expected_months = int(get_nested(config, ["panel", "expected_month_count"], default=53))
    expected_rows = expected_tracts * expected_months
    if len(panel) != expected_rows:
        raise MaterializationError(
            f"Derived panel must be complete ({expected_tracts} × {expected_months} = "
            f"{expected_rows}); observed {len(panel)} rows."
        )
    zone_month_counts = panel.groupby(ZONE_COL, observed=True)[PERIOD_COL].nunique()
    incomplete = zone_month_counts[zone_month_counts != expected_months]
    if not incomplete.empty:
        raise MaterializationError(
            "Derived panel is incomplete for some tracts. Examples: "
            f"{incomplete.head(20).to_dict()}"
        )

    return derived


def _validate_geometry(
    config: Mapping[str, Any],
    inputs: ResolvedInputs,
    cohort: pd.DataFrame,
    static: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, Any], Any]:
    geometry = gpd.read_parquet(inputs.cohort_geometry)
    geometry.columns = [str(column) for column in geometry.columns]
    ensure_unique_columns(geometry, label="cohort geometry")
    if geometry.crs is None:
        raise MaterializationError(f"Cohort geometry has no CRS: {inputs.cohort_geometry}")
    if geometry.geometry.name not in geometry.columns:
        raise MaterializationError("Cohort GeoParquet has no active geometry column.")

    id_column = choose_column(
        geometry.columns,
        [
            str(get_nested(config, ["inputs", "cohort_geometry", "id_column"], default=ZONE_COL)),
            ZONE_COL,
            "CTUID",
            "unit_id",
        ],
        label="cohort geometry ID column",
    )
    geometry = geometry.copy()
    if id_column != ZONE_COL:
        geometry[ZONE_COL] = geometry[id_column]
    geometry = normalize_zone_id_column(geometry, label="cohort geometry")
    ensure_unique_keys(geometry, [ZONE_COL], label="cohort geometry")

    cohort_ids = set(cohort[ZONE_COL].astype(str))
    geometry_ids = set(geometry[ZONE_COL].astype(str))
    if geometry_ids != cohort_ids:
        raise MaterializationError(
            "Cohort geometry IDs do not exactly equal cohort IDs. "
            f"Missing={sorted(cohort_ids - geometry_ids)[:20]}; "
            f"extra={sorted(geometry_ids - cohort_ids)[:20]}"
        )

    missing_count = int(geometry.geometry.isna().sum())
    empty_count = int(geometry.geometry.is_empty.sum())
    invalid_count = int((~geometry.geometry.is_valid).sum())
    if missing_count or empty_count or invalid_count:
        raise MaterializationError(
            "Cohort geometry contains invalid records: "
            f"missing={missing_count}, empty={empty_count}, invalid={invalid_count}."
        )

    index_map = dict(
        zip(
            cohort[ZONE_COL].astype(str),
            cohort[COHORT_INDEX_COL].astype(int),
            strict=True,
        )
    )
    geometry[COHORT_INDEX_COL] = geometry[ZONE_COL].astype(str).map(index_map).astype("int64")
    geometry = geometry.sort_values(COHORT_INDEX_COL, kind="stable").reset_index(drop=True)

    centroid_native = geometry.geometry.centroid
    centroid_wgs84 = gpd.GeoSeries(centroid_native, crs=geometry.crs).to_crs(epsg=4326)

    alignment = pd.DataFrame(
        {
            ZONE_COL: geometry[ZONE_COL].astype("string"),
            COHORT_INDEX_COL: geometry[COHORT_INDEX_COL].astype("int64"),
            "geometry_type": geometry.geometry.geom_type.astype("string"),
            "geometry_is_valid": geometry.geometry.is_valid.astype(bool),
            "geometry_is_empty": geometry.geometry.is_empty.astype(bool),
            "geometry_sha256_computed": geometry.geometry.map(_hash_geometry_wkb).astype("string"),
            "computed_centroid_x": centroid_native.x.astype(float),
            "computed_centroid_y": centroid_native.y.astype(float),
            "computed_centroid_lon": centroid_wgs84.x.astype(float),
            "computed_centroid_lat": centroid_wgs84.y.astype(float),
        }
    )

    if "geometry_sha256" in geometry.columns:
        source_hash = geometry["geometry_sha256"].astype("string")
        alignment["geometry_sha256_source"] = source_hash
        alignment["geometry_sha256_matches_source"] = source_hash.eq(
            alignment["geometry_sha256_computed"]
        )
        if not bool(alignment["geometry_sha256_matches_source"].all()):
            bad = alignment.loc[
                ~alignment["geometry_sha256_matches_source"], ZONE_COL
            ].head(20).tolist()
            raise MaterializationError(
                f"Geometry WKB hashes disagree with source geometry_sha256 for: {bad}"
            )

    static_by_id = static.set_index(ZONE_COL, drop=False)
    alignment_by_id = alignment.set_index(ZONE_COL, drop=False)
    centroid_pairs = {
        "tract_centroid_x": "computed_centroid_x",
        "tract_centroid_y": "computed_centroid_y",
        "tract_centroid_lon": "computed_centroid_lon",
        "tract_centroid_lat": "computed_centroid_lat",
    }
    max_differences: dict[str, float | None] = {}
    for static_col, computed_col in centroid_pairs.items():
        if static_col not in static.columns:
            max_differences[static_col] = None
            continue
        source = pd.to_numeric(static_by_id.loc[alignment_by_id.index, static_col], errors="coerce")
        computed = pd.to_numeric(alignment_by_id[computed_col], errors="coerce")
        alignment[f"source_{static_col}"] = source.to_numpy()
        delta_col = f"absolute_difference_{static_col}"
        alignment[delta_col] = (source.to_numpy() - computed.to_numpy()).astype(float)
        alignment[delta_col] = alignment[delta_col].abs()
        nonmissing = alignment[delta_col].dropna()
        max_differences[static_col] = float(nonmissing.max()) if not nonmissing.empty else None

    native_tolerance = 1e-6
    geographic_tolerance = 1e-6
    for static_col, maximum in max_differences.items():
        if maximum is None:
            continue
        tolerance = geographic_tolerance if static_col.endswith(("_lon", "_lat")) else native_tolerance
        if maximum > tolerance:
            raise MaterializationError(
                f"Geometry centroid alignment failed for {static_col}: max absolute "
                f"difference={maximum}, tolerance={tolerance}."
            )

    bounds = geometry.total_bounds.tolist()
    audit = {
        "status": "PASS",
        "source_path": str(inputs.cohort_geometry),
        "source_sha256": file_hash(inputs.cohort_geometry),
        "row_count": int(len(geometry)),
        "unique_zone_id_count": int(geometry[ZONE_COL].nunique()),
        "crs": str(geometry.crs),
        "crs_epsg": geometry.crs.to_epsg(),
        "geometry_type_counts": {
            str(key): int(value)
            for key, value in geometry.geometry.geom_type.value_counts().to_dict().items()
        },
        "missing_geometry_count": missing_count,
        "empty_geometry_count": empty_count,
        "invalid_geometry_count": invalid_count,
        "bounds": {
            "min_x": float(bounds[0]),
            "min_y": float(bounds[1]),
            "max_x": float(bounds[2]),
            "max_y": float(bounds[3]),
        },
        "centroid_ranges": {
            "x_min": float(alignment["computed_centroid_x"].min()),
            "x_max": float(alignment["computed_centroid_x"].max()),
            "y_min": float(alignment["computed_centroid_y"].min()),
            "y_max": float(alignment["computed_centroid_y"].max()),
            "lon_min": float(alignment["computed_centroid_lon"].min()),
            "lon_max": float(alignment["computed_centroid_lon"].max()),
            "lat_min": float(alignment["computed_centroid_lat"].min()),
            "lat_max": float(alignment["computed_centroid_lat"].max()),
        },
        "max_centroid_absolute_differences": max_differences,
        "native_centroid_tolerance": native_tolerance,
        "geographic_centroid_tolerance": geographic_tolerance,
        "geometry_membership_policy": (
            "Geometry validates the exact cohort ID set and does not redefine membership."
        ),
    }
    return alignment.reset_index(drop=True), audit, geometry


# ---------------------------------------------------------------------------
# Derived audits and reports
# ---------------------------------------------------------------------------


def _split_summary(split_assignments: pd.DataFrame) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "rows": int(len(split_assignments)),
        "zones": int(split_assignments[ZONE_COL].nunique()),
        "months": int(split_assignments[PERIOD_COL].nunique()),
    }
    for column in SPLIT_COLUMNS:
        if column not in split_assignments.columns:
            summary[column] = {"available": False}
            continue
        counts = {
            str(key): int(value)
            for key, value in split_assignments[column].value_counts(dropna=False).to_dict().items()
        }
        payload: dict[str, Any] = {
            "available": True,
            "row_counts": counts,
            "missing_rows": int(split_assignments[column].isna().sum()),
        }
        if column == "temporal_split":
            payload["month_counts"] = {
                str(key): int(value)
                for key, value in split_assignments.groupby(column, dropna=False)[PERIOD_COL]
                .nunique()
                .to_dict()
                .items()
            }
        if column == "spatial_block_split":
            per_zone = split_assignments.groupby(ZONE_COL, observed=True)[column].nunique(dropna=False)
            payload["zones_with_multiple_assignments"] = int((per_zone > 1).sum())
        summary[column] = payload
    magnitude_columns = [
        column for column in split_assignments.columns if column.startswith("magnitude_class_")
    ]
    summary["inherited_magnitude_class_columns"] = magnitude_columns
    summary["magnitude_threshold_policy"] = (
        "Columns are inherited from the frozen 540 split artifact for parity only. "
        "Cohort-native train-only thresholds are deferred to the split-building phase."
    )
    return summary


def _build_split_checks(
    config: Mapping[str, Any],
    split_assignments: pd.DataFrame,
) -> list[Check]:
    checks: list[Check] = []
    duplicate_count = int(split_assignments.duplicated(list(KEY_COLUMNS)).sum())
    checks.append(
        Check(
            "one_row_per_zone_month_in_split_assignments",
            duplicate_count == 0,
            details={"duplicate_rows": duplicate_count},
        )
    )

    for column in SPLIT_COLUMNS:
        if column not in split_assignments.columns:
            checks.append(
                Check(
                    f"{column}_present",
                    False,
                    details={"available_columns": list(split_assignments.columns)},
                )
            )
            continue
        missing = int(split_assignments[column].isna().sum())
        values = sorted(split_assignments[column].dropna().astype(str).unique().tolist())
        checks.append(
            Check(
                f"{column}_covers_every_row",
                missing == 0,
                details={"missing_rows": missing, "values": values},
            )
        )
        checks.append(
            Check(
                f"{column}_has_train_validation_test",
                set(values) == {"train", "validation", "test"},
                severity="warning" if column == "spatial_block_split" else "error",
                details={
                    "counts": {
                        str(key): int(value)
                        for key, value in split_assignments[column].value_counts().to_dict().items()
                    }
                },
            )
        )

    if "spatial_block_split" in split_assignments.columns:
        per_zone = split_assignments.groupby(ZONE_COL, observed=True)[
            "spatial_block_split"
        ].nunique(dropna=False)
        bad = per_zone[per_zone > 1]
        checks.append(
            Check(
                "spatial_block_split_constant_within_zone",
                bad.empty,
                details={"bad_zone_count": int(len(bad)), "examples": bad.head(20).to_dict()},
            )
        )

    expected_temporal = get_nested(
        config, ["splits", "temporal", "expected_row_counts"], default={}
    )
    if "temporal_split" in split_assignments.columns and isinstance(expected_temporal, Mapping):
        observed = {
            str(key): int(value)
            for key, value in split_assignments["temporal_split"].value_counts().to_dict().items()
        }
        expected_normalized = {str(key): int(value) for key, value in expected_temporal.items()}
        checks.append(
            Check(
                "temporal_split_counts_match_484_plan",
                observed == expected_normalized,
                details={"expected": expected_normalized, "observed": observed},
            )
        )

    return checks


def _finalize_checks(checks: Sequence[Check], *, summary: Mapping[str, Any]) -> dict[str, Any]:
    hard_failures = [check for check in checks if not check.passed and check.severity == "error"]
    warnings = [check for check in checks if not check.passed and check.severity == "warning"]
    status = "fail" if hard_failures else ("warning" if warnings else "pass")
    return {
        "schema_version": SCHEMA_VERSION,
        "overall_status": status,
        "hard_failure_count": len(hard_failures),
        "warning_count": len(warnings),
        "checks": [check.to_dict() for check in checks],
        "summary": to_jsonable(summary),
    }


def _dataset_checks(
    config: Mapping[str, Any],
    derived: Mapping[str, pd.DataFrame],
    cohort: pd.DataFrame,
    geometry_audit: Mapping[str, Any],
    *,
    parent_unchanged: bool,
) -> list[Check]:
    panel = derived["tract_month_panel"]
    static = derived["tract_static_features"]
    target = derived["target_water_drainage"]
    splits = derived["split_assignments"]
    cohort_ids = set(cohort[ZONE_COL].astype(str))

    checks: list[Check] = [
        Check(
            "benchmark_id_is_mtl_311_water_484_v0",
            str(config.get("benchmark_id")) == EXPECTED_BENCHMARK_ID,
            details={"benchmark_id": config.get("benchmark_id")},
        ),
        Check(
            "parent_artifacts_unchanged",
            parent_unchanged,
        ),
        Check(
            "cohort_table_has_exactly_484_unique_zone_ids",
            len(cohort) == 484 and cohort[ZONE_COL].nunique() == 484,
            details={"rows": len(cohort), "unique_zone_ids": cohort[ZONE_COL].nunique()},
        ),
        Check(
            "geometry_has_exactly_484_unique_zone_ids",
            int(geometry_audit.get("row_count", -1)) == 484
            and int(geometry_audit.get("unique_zone_id_count", -1)) == 484,
            details=geometry_audit,
        ),
        Check(
            "no_missing_empty_or_invalid_geometries",
            int(geometry_audit.get("missing_geometry_count", -1)) == 0
            and int(geometry_audit.get("empty_geometry_count", -1)) == 0
            and int(geometry_audit.get("invalid_geometry_count", -1)) == 0,
            details={
                "missing": geometry_audit.get("missing_geometry_count"),
                "empty": geometry_audit.get("empty_geometry_count"),
                "invalid": geometry_audit.get("invalid_geometry_count"),
            },
        ),
    ]

    expected_rows = int(get_nested(config, ["panel", "expected_row_count"], default=25652))
    expected_static = int(get_nested(config, ["panel", "expected_tract_count"], default=484))
    checks.extend(
        [
            Check(
                "panel_has_exactly_25652_rows",
                len(panel) == expected_rows,
                details={"expected": expected_rows, "observed": len(panel)},
            ),
            Check(
                "static_features_have_exactly_484_rows",
                len(static) == expected_static,
                details={"expected": expected_static, "observed": len(static)},
            ),
            Check(
                "target_has_exactly_25652_rows",
                len(target) == expected_rows,
                details={"expected": expected_rows, "observed": len(target)},
            ),
            Check(
                "split_assignments_have_exactly_25652_rows",
                len(splits) == expected_rows,
                details={"expected": expected_rows, "observed": len(splits)},
            ),
        ]
    )

    for label, frame in derived.items():
        observed_ids = set(frame[ZONE_COL].astype(str))
        checks.append(
            Check(
                f"{label}_zone_ids_equal_cohort_zone_ids",
                observed_ids == cohort_ids,
                details={
                    "missing": sorted(cohort_ids - observed_ids)[:20],
                    "extra": sorted(observed_ids - cohort_ids)[:20],
                },
            )
        )
        if label != "tract_static_features":
            duplicate_count = int(frame.duplicated(list(KEY_COLUMNS)).sum())
            checks.append(
                Check(
                    f"{label}_one_row_per_zone_month",
                    duplicate_count == 0,
                    details={"duplicate_rows": duplicate_count},
                )
            )

    target_col = str(get_nested(config, ["target", "columns", "count"], default="water_drainage_count"))
    if target_col not in panel.columns:
        checks.append(
            Check(
                "target_column_present_in_panel",
                False,
                details={"target_column": target_col, "panel_columns": list(panel.columns)},
            )
        )
    else:
        y = pd.to_numeric(panel[target_col], errors="coerce")
        nonnumeric = int(y.isna().sum())
        negative = int((y < 0).sum())
        noninteger = int((y.dropna() % 1 != 0).sum())
        checks.append(
            Check(
                "zero_filled_missing_target_rows",
                nonnumeric == 0,
                details={"missing_or_nonnumeric": nonnumeric},
            )
        )
        checks.append(
            Check(
                "target_counts_nonnegative_integers",
                nonnumeric == 0 and negative == 0 and noninteger == 0,
                details={
                    "missing_or_nonnumeric": nonnumeric,
                    "negative": negative,
                    "noninteger": noninteger,
                },
            )
        )

    sovi_columns = [column for column in panel.columns if "sovi" in column.casefold()]
    checks.append(
        Check(
            "no_sovi_columns_in_track_a",
            not sovi_columns,
            details={"sovi_like_columns": sovi_columns},
        )
    )

    # A successful SVI join means that every retained tract has at least one
    # inherited SVI-derived value. It does not require every individual SVI
    # diagnostic or score representation to be non-null.
    #
    # The previous implementation selected only a preferred subset such as
    # svi_percentile when that column existed. A partially nullable diagnostic
    # column could therefore make the join appear incomplete even though other
    # inherited SVI fields proved that all tracts matched successfully.
    svi_columns = [
        column
        for column in static.columns
        if str(column).casefold().startswith("svi_")
    ]

    if svi_columns:
        matched = ~static[svi_columns].isna().all(axis=1)
        svi_rate = float(matched.mean())
        missing_svi_zone_ids = (
            static.loc[~matched, ZONE_COL]
            .astype(str)
            .sort_values()
            .tolist()
        )
    else:
        svi_rate = 0.0
        missing_svi_zone_ids = sorted(static[ZONE_COL].astype(str).tolist())

    checks.append(
        Check(
            "svi_join_success_rate_equals_1",
            bool(svi_columns)
            and math.isclose(svi_rate, 1.0, rel_tol=0.0, abs_tol=0.0),
            severity="error",
            details={
                "svi_columns": svi_columns,
                "svi_column_count": len(svi_columns),
                "matched_tract_count": int(
                    len(static) - len(missing_svi_zone_ids)
                ),
                "total_tract_count": int(len(static)),
                "missing_svi_tract_count": len(missing_svi_zone_ids),
                "missing_svi_zone_ids": missing_svi_zone_ids[:20],
                "success_rate": svi_rate,
            },
        )
    )

    expected_temporal = get_nested(
        config, ["splits", "temporal", "expected_row_counts"], default={}
    )
    if "temporal_split" in splits.columns and isinstance(expected_temporal, Mapping):
        observed_temporal = {
            str(key): int(value)
            for key, value in splits["temporal_split"].value_counts().to_dict().items()
        }
        expected_temporal_normalized = {
            str(key): int(value) for key, value in expected_temporal.items()
        }
        checks.append(
            Check(
                "temporal_split_counts_equal_17424_3872_4356",
                observed_temporal == expected_temporal_normalized,
                details={
                    "expected": expected_temporal_normalized,
                    "observed": observed_temporal,
                },
            )
        )

    # These are policy checks: the panel intentionally contains target and
    # retrospective columns, while downstream feature builders must enforce the
    # forecasting allow-list declared by the config.
    forecasting_policy = get_nested(config, ["prediction_settings", "forecasting_v0"], default={})
    policy_ok = (
        isinstance(forecasting_policy, Mapping)
        and not bool(forecasting_policy.get("allow_same_month_water_drainage_count_as_feature", True))
        and not bool(forecasting_policy.get("allow_same_month_total_311_all_as_feature", True))
        and not bool(
            forecasting_policy.get("allow_same_month_total_311_non_water_drainage_as_feature", True)
        )
    )
    checks.append(
        Check(
            "forecasting_features_have_no_future_information_policy_declared",
            policy_ok,
            details=forecasting_policy,
        )
    )

    return checks


def _build_missingness_report(derived: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for artifact, frame in derived.items():
        row_count = len(frame)
        for column in frame.columns:
            missing = int(frame[column].isna().sum())
            rows.append(
                {
                    "benchmark_id": EXPECTED_BENCHMARK_ID,
                    "artifact": artifact,
                    "column": column,
                    "dtype": str(frame[column].dtype),
                    "row_count": row_count,
                    "missing_count": missing,
                    "missing_fraction": float(missing / row_count) if row_count else None,
                    "nonmissing_count": int(row_count - missing),
                    "unique_nonmissing_count": int(frame[column].nunique(dropna=True)),
                }
            )
    return pd.DataFrame(rows)


def _build_input_inventory(
    inputs: ResolvedInputs,
    *,
    parent_hashes: Mapping[str, str],
    cohort_hashes: Mapping[str, str],
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for name, path in inputs.parent_artifact_paths().items():
        rows.append(
            {
                "name": name,
                "role": "frozen_parent_input",
                "path": str(path),
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
                "sha256": parent_hashes.get(name),
            }
        )
    for name, path in inputs.cohort_artifact_paths().items():
        rows.append(
            {
                "name": name,
                "role": "cohort_contract_input",
                "path": str(path),
                "exists": path.exists(),
                "size_bytes": path.stat().st_size if path.exists() and path.is_file() else None,
                "sha256": cohort_hashes.get(name),
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "benchmark_id": EXPECTED_BENCHMARK_ID,
        "generated_at": utc_now_iso(),
        "inputs": rows,
    }


def _render_inventory_report(inventory: Mapping[str, Any]) -> str:
    lines = [
        "# Input inventory — Montréal 311 Water/Drainage Benchmark 1–484",
        "",
        f"Generated at: `{inventory.get('generated_at')}`",
        "",
        "| Role | Name | Exists | Size bytes | SHA-256 | Path |",
        "|---|---|:---:|---:|---|---|",
    ]
    for record in inventory.get("inputs", []):
        lines.append(
            "| `{role}` | `{name}` | `{exists}` | {size} | `{sha}` | `{path}` |".format(
                role=record.get("role", ""),
                name=record.get("name", ""),
                exists=record.get("exists", False),
                size=record.get("size_bytes", ""),
                sha=record.get("sha256", ""),
                path=record.get("path", ""),
            )
        )
    lines.extend(
        [
            "",
            "The parent benchmark artifacts are read-only. The 484 release is an exact "
            "ID-filtered derivative, not a raw 311 reconstruction.",
            "",
        ]
    )
    return "\n".join(lines)


def _render_split_report(
    split_summary: Mapping[str, Any],
    split_validation: Mapping[str, Any],
) -> str:
    lines = [
        "# Split Report — Montréal 311 Water/Drainage Benchmark 1–484",
        "",
        f"Generated at: `{utc_now_iso()}`",
        "",
        f"Benchmark ID: `{EXPECTED_BENCHMARK_ID}`",
        "",
        f"Validation status: `{split_validation.get('overall_status')}`",
        "",
        "## Summary",
        "",
        f"- Rows: **{split_summary.get('rows')}**",
        f"- Tracts: **{split_summary.get('zones')}**",
        f"- Months: **{split_summary.get('months')}**",
        "",
    ]
    for column in SPLIT_COLUMNS:
        payload = split_summary.get(column, {})
        lines.extend([f"## `{column}`", ""])
        if not payload.get("available"):
            lines.extend(["_Not available._", ""])
            continue
        lines.extend(["| Partition | Rows |", "|---|---:|"])
        for key, value in sorted(payload.get("row_counts", {}).items()):
            lines.append(f"| `{key}` | {value} |")
        if payload.get("month_counts"):
            lines.extend(["", "Month counts:", ""])
            for key, value in sorted(payload["month_counts"].items()):
                lines.append(f"- `{key}`: {value}")
        lines.append("")

    inherited = split_summary.get("inherited_magnitude_class_columns", [])
    lines.extend(
        [
            "## Magnitude-class note",
            "",
            "The materializer does not fit cohort-native magnitude thresholds. Existing "
            "magnitude-class columns are retained unchanged from the frozen 540 split "
            "artifact only for parity and provenance.",
            "",
            f"Inherited columns: `{inherited}`",
            "",
            "Cohort-native train-only thresholds and the separately labeled "
            "`spatial_block_native_484` sensitivity split belong to the later split-building phase.",
            "",
            "## Validation checks",
            "",
            "| Check | Passed | Severity | Details |",
            "|---|:---:|---|---|",
        ]
    )
    for check in split_validation.get("checks", []):
        details = json.dumps(check.get("details"), ensure_ascii=False, sort_keys=True)
        lines.append(
            f"| `{check.get('name')}` | `{check.get('passed')}` | "
            f"`{check.get('severity')}` | `{details[:700]}` |"
        )
    lines.append("")
    return "\n".join(lines)


def _render_dataset_report(
    *,
    derived: Mapping[str, pd.DataFrame],
    cohort_diagnostics: Mapping[str, Any],
    geometry_audit: Mapping[str, Any],
    validation: Mapping[str, Any],
    outputs: MaterializationOutputs,
    parent_integrity: Mapping[str, Any],
) -> str:
    panel = derived["tract_month_panel"]
    target_col = "water_drainage_count"
    y = pd.to_numeric(panel[target_col], errors="coerce") if target_col in panel.columns else None
    lines = [
        "# Dataset Report — Montréal 311 Water/Drainage Benchmark 1–484",
        "",
        f"Generated at: `{utc_now_iso()}`",
        "",
        f"Benchmark ID: `{EXPECTED_BENCHMARK_ID}`",
        "",
        f"Validation status: `{validation.get('overall_status')}`",
        "",
        "## Derivation contract",
        "",
        "This release is an exact semi-join of the frozen 540-tract Benchmark 1 "
        "artifacts to Claudia's canonical 484-tract City of Montréal cohort. Raw 311 "
        "records, grid assignment, SVI values, target values, lag fields, and existing "
        "split assignments are not recomputed.",
        "",
        "## Cohort summary",
        "",
        f"- Parent tracts: **{cohort_diagnostics.get('expected_parent_tract_count')}**",
        f"- Included tracts: **{cohort_diagnostics.get('included_count')}**",
        f"- Excluded tracts: **{cohort_diagnostics.get('excluded_count')}**",
        f"- Included ID-set SHA-256: `{cohort_diagnostics.get('included_zone_id_set_sha256')}`",
        f"- Excluded ID-set SHA-256: `{cohort_diagnostics.get('excluded_zone_id_set_sha256')}`",
        "",
        "## Materialized shapes",
        "",
        "| Artifact | Rows | Tracts | Months | Columns |",
        "|---|---:|---:|---:|---:|",
    ]
    for label, frame in derived.items():
        summary = _frame_shape_summary(frame)
        lines.append(
            f"| `{label}` | {summary.get('rows')} | {summary.get('unique_tracts', '')} | "
            f"{summary.get('unique_months', '')} | {summary.get('columns')} |"
        )

    lines.extend(
        [
            "",
            "## Geometry alignment",
            "",
            f"- CRS: `{geometry_audit.get('crs')}`",
            f"- Geometry rows: **{geometry_audit.get('row_count')}**",
            f"- Missing / empty / invalid: **{geometry_audit.get('missing_geometry_count')} / "
            f"{geometry_audit.get('empty_geometry_count')} / {geometry_audit.get('invalid_geometry_count')}**",
            f"- Geometry types: `{geometry_audit.get('geometry_type_counts')}`",
            f"- Maximum centroid differences: `{geometry_audit.get('max_centroid_absolute_differences')}`",
            "",
            "Geometry validates the exact ID set and positions. It is not used to infer or "
            "change cohort membership.",
            "",
            "## Target summary",
            "",
        ]
    )
    if y is not None and not y.isna().any():
        lines.extend(
            [
                f"- Total: **{float(y.sum())}**",
                f"- Mean: **{float(y.mean())}**",
                f"- Maximum: **{float(y.max())}**",
                f"- Positive rate: **{float((y > 0).mean())}**",
            ]
        )
    else:
        lines.append("_Target summary unavailable._")

    lines.extend(
        [
            "",
            "## Parent integrity",
            "",
            f"- Parent tree change count: **{parent_integrity.get('tree_change_count')}**",
            f"- Configured parent artifact hash mismatches: **{parent_integrity.get('hash_mismatch_count')}**",
            "",
            "## Validation checks",
            "",
            "| Check | Passed | Severity | Details |",
            "|---|:---:|---|---|",
        ]
    )
    for check in validation.get("checks", []):
        details = json.dumps(check.get("details"), ensure_ascii=False, sort_keys=True)
        lines.append(
            f"| `{check.get('name')}` | `{check.get('passed')}` | "
            f"`{check.get('severity')}` | `{details[:700]}` |"
        )

    lines.extend(["", "## Output artifacts", "", "| Artifact | Path |", "|---|---|"])
    for label, path in outputs.files().items():
        lines.append(f"| `{label}` | `{path}` |")
    lines.extend(
        [
            "",
            "## Deferred operations",
            "",
            "- Recompute split-specific magnitude thresholds on the 484 training rows.",
            "- Build the separately labeled native-484 spatial-block sensitivity split.",
            "- Rebuild graph topology from the canonical 484 geometry.",
            "- Retrain A0–A3 and graph controls under the isolated benchmark ID.",
            "",
        ]
    )
    return "\n".join(lines)


def _plot_cohort_positions(
    *,
    cohort_geometry: Any,
    inputs: ResolvedInputs,
    destination: Path,
) -> tuple[bool, str | None]:
    """Write an included/excluded tract map when matplotlib is available."""

    if plt is None:
        return False, "matplotlib is unavailable"

    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        figure, axis = plt.subplots(figsize=(10, 10))

        background = None
        if inputs.universe_geometry is not None:
            try:
                background = gpd.read_parquet(inputs.universe_geometry)
            except Exception:
                background = None
        elif inputs.excluded_geometry is not None:
            try:
                background = gpd.read_parquet(inputs.excluded_geometry)
            except Exception:
                background = None

        if background is not None and not background.empty:
            if background.crs != cohort_geometry.crs:
                background = background.to_crs(cohort_geometry.crs)
            background.plot(ax=axis, alpha=0.25, edgecolor="black", linewidth=0.25)

        cohort_geometry.plot(ax=axis, alpha=0.75, edgecolor="black", linewidth=0.25)
        axis.set_title("Benchmark 1–484 canonical tract cohort")
        axis.set_axis_off()
        figure.tight_layout()

        temporary = destination.with_name(
            f".{destination.stem}.{uuid.uuid4().hex}.tmp{destination.suffix}"
        )
        figure.savefig(temporary, dpi=180, bbox_inches="tight")
        plt.close(figure)
        os.replace(temporary, destination)
        return True, None
    except Exception as exc:  # Map is diagnostic, not a membership input.
        try:
            plt.close("all")
        except Exception:
            pass
        return False, str(exc)


# ---------------------------------------------------------------------------
# Staging and release handling
# ---------------------------------------------------------------------------


def _staging_root_for(final_root: Path) -> Path:
    return final_root.parent / f".{final_root.name}.materialize.{os.getpid()}.{uuid.uuid4().hex}"


def _map_to_staging(path: Path, *, final_root: Path, staging_root: Path) -> Path:
    try:
        relative = path.resolve(strict=False).relative_to(final_root.resolve(strict=False))
    except ValueError as exc:
        raise MaterializationError(f"Output path is outside final root: {path}") from exc
    return staging_root / relative


def _staged_outputs(outputs: MaterializationOutputs, staging_root: Path) -> MaterializationOutputs:
    mapped = {
        key: _map_to_staging(path, final_root=outputs.output_root, staging_root=staging_root)
        for key, path in outputs.files().items()
    }
    return MaterializationOutputs(
        output_root=staging_root,
        tract_month_panel=mapped["tract_month_panel"],
        tract_static_features=mapped["tract_static_features"],
        target_water_drainage=mapped["target_water_drainage"],
        split_assignments=mapped["split_assignments"],
        split_metadata=mapped["split_metadata"],
        split_validation=mapped["split_validation"],
        split_report=mapped["split_report"],
        dataset_validation=mapped["dataset_validation"],
        dataset_report=mapped["dataset_report"],
        feature_dictionary=mapped["feature_dictionary"],
        missingness_report=mapped["missingness_report"],
        spatial_join_audit=mapped["spatial_join_audit"],
        cohort_filter_audit=mapped["cohort_filter_audit"],
        cohort_manifest=mapped["cohort_manifest"],
        geography_alignment_audit=mapped["geography_alignment_audit"],
        geography_alignment_by_tract=mapped["geography_alignment_by_tract"],
        provenance=mapped["provenance"],
        input_inventory_json=mapped["input_inventory_json"],
        input_inventory_report=mapped["input_inventory_report"],
        parent_integrity_manifest=mapped["parent_integrity_manifest"],
        release_manifest=mapped["release_manifest"],
        cohort_position_map=mapped.get("cohort_position_map"),
    )


def _existing_release_status(outputs: MaterializationOutputs) -> dict[str, Any] | None:
    if not outputs.output_root.exists():
        return None
    if not outputs.release_manifest.exists() or not outputs.dataset_validation.exists():
        return {
            "valid": False,
            "reason": "output root exists without release manifest and dataset validation",
        }
    try:
        manifest = load_json(outputs.release_manifest)
        validation = load_json(outputs.dataset_validation)
    except Exception as exc:
        return {"valid": False, "reason": f"could not read existing release metadata: {exc}"}
    valid = (
        manifest.get("benchmark_id") == EXPECTED_BENCHMARK_ID
        and str(validation.get("overall_status", "")).casefold() in {"pass", "warning"}
    )
    return {
        "valid": valid,
        "reason": None if valid else "existing manifest/validation does not match the 484 contract",
        "manifest": manifest,
        "validation": validation,
    }


def _artifact_manifest_records(
    staged: MaterializationOutputs,
    final: MaterializationOutputs,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    staged_files = staged.files()
    final_files = final.files()
    for label, staged_path in staged_files.items():
        if label == "release_manifest" or not staged_path.exists() or not staged_path.is_file():
            continue
        records.append(
            {
                "label": label,
                "path": str(final_files[label]),
                "sha256": file_hash(staged_path),
                "size_bytes": staged_path.stat().st_size,
            }
        )
    return records


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def run_materialize_484_benchmark(
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    repo_root: str | Path | None = None,
    *,
    dry_run: bool = False,
    skip_existing_valid: bool | None = None,
) -> dict[str, Any]:
    """Build the isolated exact-484 derivative of Benchmark 1.

    Parameters
    ----------
    config_path:
        Complete 484 benchmark YAML/JSON config.
    repo_root:
        Repository root. Auto-detected when omitted.
    dry_run:
        Validate and derive all in-memory artifacts without writing outputs.
    skip_existing_valid:
        Override ``runtime.skip_existing_valid_artifacts``. When true, a valid
        existing release returns without rewriting it. Invalid/partial existing
        roots always fail closed.
    """

    require_runtime_dependencies()
    wall_start = time.perf_counter()
    cpu_start = time.process_time()

    root = Path(repo_root).resolve() if repo_root is not None else find_repo_root()
    resolved_config_path = _resolve_required(
        config_path,
        repo_root=root,
        label="484 benchmark config",
    )
    config = load_config(resolved_config_path)
    inputs = _resolve_inputs(config, root, resolved_config_path)
    outputs = _resolve_outputs(config, root)
    _validate_config_and_output_guards(config, inputs, outputs, root)

    configured_skip = bool(
        get_nested(config, ["runtime", "skip_existing_valid_artifacts"], default=True)
    )
    should_skip = configured_skip if skip_existing_valid is None else bool(skip_existing_valid)
    existing = _existing_release_status(outputs)
    if existing is not None:
        if existing.get("valid") and should_skip:
            return {
                "status": "skipped_existing_valid",
                "benchmark_id": EXPECTED_BENCHMARK_ID,
                "config_path": str(resolved_config_path),
                "output_root": str(outputs.output_root),
                "outputs": outputs.to_dict(),
                "validation_status": existing.get("validation", {}).get("overall_status"),
            }
        raise MaterializationError(
            f"484 output root already exists and will not be overwritten: {outputs.output_root}. "
            f"Reason: {existing.get('reason') or 'skip_existing_valid is false'}."
        )

    parent_tree_before = _tree_snapshot(inputs.parent_output_root)
    parent_hashes_before = {
        name: file_hash(path) for name, path in inputs.parent_artifact_paths().items()
    }
    cohort_hashes = {
        name: file_hash(path)
        for name, path in inputs.cohort_artifact_paths().items()
        if path.is_file()
    }

    cohort, crosswalk, included_ids, excluded_ids, cohort_diagnostics = _load_and_validate_cohort(
        config, inputs
    )
    crosswalk_ids = set(crosswalk[ZONE_COL].astype(str))
    parent_tables = _load_and_validate_parent_tables(
        config, inputs, crosswalk_ids=crosswalk_ids
    )
    derived = _materialize_filtered_tables(config, parent_tables, cohort)
    geography_alignment, geography_audit, cohort_geometry = _validate_geometry(
        config,
        inputs,
        cohort,
        derived["tract_static_features"],
    )

    split_summary = _split_summary(derived["split_assignments"])
    split_checks = _build_split_checks(config, derived["split_assignments"])
    split_validation = _finalize_checks(split_checks, summary=split_summary)
    if split_validation["overall_status"] == "fail":
        raise MaterializationError(
            "Filtered split assignments failed validation: "
            f"{[c['name'] for c in split_validation['checks'] if not c['passed'] and c['severity'] == 'error']}"
        )

    missingness = _build_missingness_report(derived)
    inventory = _build_input_inventory(
        inputs,
        parent_hashes=parent_hashes_before,
        cohort_hashes=cohort_hashes,
    )

    # Hash/tree comparison before any output writes. Path guards make writes to
    # the parent impossible; the second comparison after staging proves it.
    parent_tree_mid = _tree_snapshot(inputs.parent_output_root)
    tree_comparison_mid = _compare_tree_snapshots(parent_tree_before, parent_tree_mid)
    parent_hashes_mid = {
        name: file_hash(path) for name, path in inputs.parent_artifact_paths().items()
    }
    hash_mismatches_mid = sorted(
        name
        for name in parent_hashes_before
        if parent_hashes_before[name] != parent_hashes_mid[name]
    )
    parent_unchanged_mid = (
        tree_comparison_mid["change_count"] == 0 and not hash_mismatches_mid
    )
    if not parent_unchanged_mid:
        raise MaterializationError(
            "Protected parent benchmark changed during materialization validation. "
            f"Tree changes={tree_comparison_mid}; hash mismatches={hash_mismatches_mid}"
        )

    dataset_checks = _dataset_checks(
        config,
        derived,
        cohort,
        geography_audit,
        parent_unchanged=parent_unchanged_mid,
    )
    dataset_summary = {
        "benchmark_id": EXPECTED_BENCHMARK_ID,
        "cohort": cohort_diagnostics,
        "artifacts": {label: _frame_shape_summary(frame) for label, frame in derived.items()},
        "geometry": geography_audit,
        "split_summary": split_summary,
    }
    dataset_validation = _finalize_checks(dataset_checks, summary=dataset_summary)
    if dataset_validation["overall_status"] == "fail":
        failures = [
            check["name"]
            for check in dataset_validation["checks"]
            if not check["passed"] and check["severity"] == "error"
        ]
        raise MaterializationError(f"Derived dataset failed validation checks: {failures}")

    planned_result = {
        "status": "dry_run_completed" if dry_run else "validated_ready_to_write",
        "benchmark_id": EXPECTED_BENCHMARK_ID,
        "config_path": str(resolved_config_path),
        "output_root": str(outputs.output_root),
        "outputs": outputs.to_dict(),
        "parent_shapes": {
            label: _frame_shape_summary(frame) for label, frame in parent_tables.items()
        },
        "derived_shapes": {
            label: _frame_shape_summary(frame) for label, frame in derived.items()
        },
        "cohort": cohort_diagnostics,
        "validation_status": dataset_validation["overall_status"],
        "split_validation_status": split_validation["overall_status"],
    }
    if dry_run:
        planned_result["wall_clock_seconds"] = time.perf_counter() - wall_start
        planned_result["cpu_seconds"] = time.process_time() - cpu_start
        return planned_result

    staging_root = _staging_root_for(outputs.output_root)
    if staging_root.exists():
        shutil.rmtree(staging_root)
    staged = _staged_outputs(outputs, staging_root)

    try:
        staging_root.mkdir(parents=True, exist_ok=False)

        _atomic_write_dataframe(derived["tract_month_panel"], staged.tract_month_panel)
        _atomic_write_dataframe(derived["tract_static_features"], staged.tract_static_features)
        _atomic_write_dataframe(derived["target_water_drainage"], staged.target_water_drainage)
        _atomic_write_dataframe(derived["split_assignments"], staged.split_assignments)
        _atomic_write_dataframe(missingness, staged.missingness_report)
        _atomic_write_dataframe(geography_alignment, staged.geography_alignment_by_tract)

        # Feature definitions are cohort-invariant and are preserved byte-for-byte.
        _atomic_copy(inputs.parent_feature_dictionary, staged.feature_dictionary)
        # This audit documents the original 540 grid assignment. The 484-specific
        # cohort/geography audits are written separately and make the scope explicit.
        _atomic_copy(inputs.parent_spatial_join_audit, staged.spatial_join_audit)

        split_metadata = {
            "schema_version": SCHEMA_VERSION,
            "benchmark_id": EXPECTED_BENCHMARK_ID,
            "generated_at": utc_now_iso(),
            "assignment_policy": get_nested(
                config,
                ["splits", "official_assignment_policy"],
                default="inherit_parent_assignments_then_exact_filter_to_484",
            ),
            "parent_split_assignments_path": str(inputs.parent_split_assignments),
            "parent_split_assignments_sha256": parent_hashes_before["split_assignments"],
            "summary": split_summary,
            "deferred": {
                "cohort_native_magnitude_thresholds": True,
                "native_484_spatial_block_sensitivity": True,
            },
        }
        write_json(staged.split_metadata, split_metadata)
        write_json(staged.split_validation, split_validation)
        write_markdown(
            staged.split_report,
            _render_split_report(split_summary, split_validation),
        )

        cohort_filter_audit = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS",
            "benchmark_id": EXPECTED_BENCHMARK_ID,
            "generated_at": utc_now_iso(),
            "membership_policy": get_nested(config, ["cohort", "membership_policy"]),
            "filter_method": get_nested(config, ["cohort", "filter_method"]),
            "semi_join_key": get_nested(config, ["materialization", "semi_join_key"], default=ZONE_COL),
            "parent_tract_count": len(crosswalk_ids),
            "included_tract_count": len(included_ids),
            "excluded_tract_count": len(excluded_ids),
            "included_zone_ids_sha256": _hash_id_set(included_ids),
            "excluded_zone_ids_sha256": _hash_id_set(excluded_ids),
            "included_zone_ids": included_ids,
            "excluded_zone_ids": excluded_ids,
            "source_and_derived_shapes": {
                label: {
                    "parent": _frame_shape_summary(parent_tables[label]),
                    "derived": _frame_shape_summary(derived[label]),
                    "parent_value_projection_exact": True,
                }
                for label in PRIMARY_PARENT_TABLE_KEYS
            },
        }
        write_json(staged.cohort_filter_audit, cohort_filter_audit)

        cohort_manifest = {
            "schema_version": SCHEMA_VERSION,
            "benchmark_id": EXPECTED_BENCHMARK_ID,
            "cohort_id": get_nested(config, ["cohort", "cohort_id"]),
            "declared_scope": get_nested(config, ["cohort", "declared_scope"]),
            "membership_policy": get_nested(config, ["cohort", "membership_policy"]),
            "cohort_table_path": str(inputs.cohort_table),
            "cohort_table_sha256": cohort_hashes["cohort_table"],
            "crosswalk_path": str(inputs.cohort_crosswalk),
            "crosswalk_sha256": cohort_hashes["cohort_crosswalk"],
            "geometry_path": str(inputs.cohort_geometry),
            "geometry_sha256": cohort_hashes["cohort_geometry"],
            "zone_id_set_sha256": _hash_id_set(included_ids),
            "tracts": cohort.to_dict(orient="records"),
        }
        write_json(staged.cohort_manifest, cohort_manifest)
        write_json(staged.geography_alignment_audit, geography_audit)
        write_json(staged.input_inventory_json, inventory)
        write_markdown(staged.input_inventory_report, _render_inventory_report(inventory))

        map_written = False
        map_warning = None
        if staged.cohort_position_map is not None:
            map_written, map_warning = _plot_cohort_positions(
                cohort_geometry=cohort_geometry,
                inputs=inputs,
                destination=staged.cohort_position_map,
            )

        parent_tree_after = _tree_snapshot(inputs.parent_output_root)
        tree_comparison = _compare_tree_snapshots(parent_tree_before, parent_tree_after)
        parent_hashes_after = {
            name: file_hash(path) for name, path in inputs.parent_artifact_paths().items()
        }
        hash_mismatches = sorted(
            name
            for name in parent_hashes_before
            if parent_hashes_before[name] != parent_hashes_after[name]
        )
        parent_unchanged = tree_comparison["change_count"] == 0 and not hash_mismatches
        if not parent_unchanged:
            raise MaterializationError(
                "Protected parent benchmark changed while staging outputs. "
                f"Tree changes={tree_comparison}; hash mismatches={hash_mismatches}"
            )

        parent_integrity = {
            "schema_version": SCHEMA_VERSION,
            "status": "PASS",
            "protected_root": str(inputs.parent_output_root),
            "tree_file_count_before": len(parent_tree_before),
            "tree_file_count_after": len(parent_tree_after),
            "tree_change_count": int(tree_comparison["change_count"]),
            "tree_changes": tree_comparison,
            "hash_mismatch_count": len(hash_mismatches),
            "hash_mismatches": hash_mismatches,
            "configured_parent_artifact_hashes_before": parent_hashes_before,
            "configured_parent_artifact_hashes_after": parent_hashes_after,
        }
        write_json(staged.parent_integrity_manifest, parent_integrity)

        provenance = {
            "schema_version": SCHEMA_VERSION,
            "benchmark_id": EXPECTED_BENCHMARK_ID,
            "benchmark_version": config.get("version"),
            "generated_at": utc_now_iso(),
            "script": {"name": SCRIPT_NAME, "version": SCRIPT_VERSION},
            "git_commit_hash": _git_commit_hash(root),
            "config_path": str(resolved_config_path),
            "config_sha256": file_hash(resolved_config_path),
            "loaded_config_hash": config_hash(config),
            "benchmark_lineage": get_nested(config, ["benchmark_lineage"], default={}),
            "parent_config_path": str(inputs.parent_config),
            "parent_config_sha256": parent_hashes_before["parent_config"],
            "parent_artifact_paths": {
                name: str(path) for name, path in inputs.parent_artifact_paths().items()
            },
            "parent_artifact_hashes": parent_hashes_before,
            "cohort_artifact_paths": {
                name: str(path) for name, path in inputs.cohort_artifact_paths().items()
            },
            "cohort_artifact_hashes": cohort_hashes,
            "included_zone_id_set_sha256": _hash_id_set(included_ids),
            "excluded_zone_id_set_sha256": _hash_id_set(excluded_ids),
            "source_row_counts": {
                label: len(frame) for label, frame in parent_tables.items()
            },
            "filtered_row_counts": {label: len(frame) for label, frame in derived.items()},
            "number_of_tracts": int(derived["tract_month_panel"][ZONE_COL].nunique()),
            "number_of_months": int(derived["tract_month_panel"][PERIOD_COL].nunique()),
            "number_of_tract_month_rows": int(len(derived["tract_month_panel"])),
            "temporal_split_windows": get_nested(config, ["splits", "temporal"], default={}),
            "split_assignment_source": "filtered_parent_split_assignments",
            "feature_inheritance_policy": get_nested(
                config, ["features", "feature_inheritance_policy"]
            ),
            "parent_integrity_check": parent_integrity,
            "environment": _environment_payload(),
            "diagnostic_map": {
                "requested": staged.cohort_position_map is not None,
                "written": map_written,
                "warning": map_warning,
            },
        }
        write_json(staged.provenance, provenance)

        # Rewrite dataset validation with the final parent-integrity result.
        final_dataset_checks = _dataset_checks(
            config,
            derived,
            cohort,
            geography_audit,
            parent_unchanged=parent_unchanged,
        )
        final_dataset_validation = _finalize_checks(
            final_dataset_checks,
            summary=dataset_summary,
        )
        if final_dataset_validation["overall_status"] == "fail":
            raise MaterializationError("Final dataset validation failed after staging.")
        write_json(staged.dataset_validation, final_dataset_validation)

        report_text = _render_dataset_report(
            derived=derived,
            cohort_diagnostics=cohort_diagnostics,
            geometry_audit=geography_audit,
            validation=final_dataset_validation,
            outputs=outputs,
            parent_integrity=parent_integrity,
        )
        write_markdown(staged.dataset_report, report_text)

        artifacts = _artifact_manifest_records(staged, outputs)
        release_manifest = {
            "schema_version": SCHEMA_VERSION,
            "benchmark_id": EXPECTED_BENCHMARK_ID,
            "benchmark_version": config.get("version"),
            "status": "PASS",
            "generated_at": utc_now_iso(),
            "config_path": str(resolved_config_path),
            "config_sha256": file_hash(resolved_config_path),
            "output_root": str(outputs.output_root),
            "artifact_count": len(artifacts),
            "artifacts": artifacts,
            "deferred_outputs": [
                "target_thresholds_temporal.json",
                "target_thresholds_random_debug.json",
                "target_thresholds_spatial_block.json",
                "split_assignments_native_484_spatial.parquet",
                "split_metadata_native_484_spatial.json",
            ],
        }
        write_json(staged.release_manifest, release_manifest)

        # The final output root must remain absent until the entire staged release
        # is valid. os.replace then publishes it as one directory-level operation.
        outputs.output_root.parent.mkdir(parents=True, exist_ok=True)
        if outputs.output_root.exists():
            raise MaterializationError(
                f"Final output root appeared during staging; refusing replacement: {outputs.output_root}"
            )
        os.replace(staging_root, outputs.output_root)

    except Exception:
        if staging_root.exists():
            shutil.rmtree(staging_root, ignore_errors=True)
        raise

    result = {
        "status": "completed",
        "benchmark_id": EXPECTED_BENCHMARK_ID,
        "config_path": str(resolved_config_path),
        "output_root": str(outputs.output_root),
        "outputs": outputs.to_dict(),
        "parent_shapes": {
            label: _frame_shape_summary(frame) for label, frame in parent_tables.items()
        },
        "derived_shapes": {
            label: _frame_shape_summary(frame) for label, frame in derived.items()
        },
        "cohort": cohort_diagnostics,
        "validation_status": dataset_validation["overall_status"],
        "split_validation_status": split_validation["overall_status"],
        "wall_clock_seconds": time.perf_counter() - wall_start,
        "cpu_seconds": time.process_time() - cpu_start,
    }
    return result


def materialization_brief(result: Mapping[str, Any]) -> str:
    """Return a concise stable summary for the thin CLI wrapper."""

    derived = result.get("derived_shapes", {})
    panel = derived.get("tract_month_panel", {}) if isinstance(derived, Mapping) else {}
    outputs = result.get("outputs", {})
    return (
        "Benchmark 1–484 materialization completed.\n"
        f"Status: {result.get('status')}\n"
        f"Benchmark ID: {result.get('benchmark_id')}\n"
        f"Validation: {result.get('validation_status')}\n"
        f"Split validation: {result.get('split_validation_status')}\n"
        f"Tracts: {panel.get('unique_tracts')}\n"
        f"Months: {panel.get('unique_months')}\n"
        f"Panel rows: {panel.get('rows')}\n"
        f"Output root: {result.get('output_root')}\n"
        f"Dataset report: {outputs.get('dataset_report') if isinstance(outputs, Mapping) else None}\n"
    )


__all__ = [
    "DEFAULT_CONFIG_PATH",
    "EXPECTED_BENCHMARK_ID",
    "MaterializationError",
    "MaterializationOutputs",
    "ResolvedInputs",
    "materialization_brief",
    "run_materialize_484_benchmark",
]
