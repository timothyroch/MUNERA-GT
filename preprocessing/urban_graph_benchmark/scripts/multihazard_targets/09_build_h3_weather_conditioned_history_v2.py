#!/usr/bin/env python3
"""
Build and freeze the exact causal 12-month autoregressive history for
H3_weather_conditioned_311_v2.

This is a deterministic compatibility derivative of the frozen H3-v2 target.
It does not recompute the weather-conditioned ontology.

Scientific design
-----------------
The existing frozen H3-v1 history artifact already defines the canonical
53-graph x 484-node x 12-history-position temporal alignment. This script
uses that artifact only as a frozen structural template and first proves that
its observed history values are exactly the corresponding frozen H3-v1 target
months. Only after that proof does it substitute the frozen H3-v2 target values
at the same source-month positions.

Consequently:
- graph/node/history-position alignment is inherited exactly;
- pre-H3-source positions remain unavailable (NaN + mask=False);
- no future or target-month H3 value can enter history;
- the availability mask remains exactly equal to H3-v1 history because H3-v2
  has the same Jan-2022..Apr-2026 observed availability window;
- May 2026 remains unavailable as a source month.

The final artifact is frozen directly with SHA256SUMS because it is a
deterministic derivative of already-frozen and independently audited inputs.

Expected repository location
----------------------------
urban_graph_benchmark/scripts/multihazard_targets/
    09_build_h3_weather_conditioned_history_v2.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


SCRIPT_VERSION = "1.0.0"

BASE_REL = Path("data/ville_ai_unified_484_v0_ugnnv2")

H3_V1_TARGET_REL = (
    BASE_REL / "multihazard_targets/H3_winter_311_v1"
)

H3_V2_TARGET_REL = (
    BASE_REL / "multihazard_targets/H3_weather_conditioned_311_v2"
)

H3_V1_HISTORY_REL = (
    BASE_REL / "multihazard_histories/H3_winter_311_history_v1"
)

H3_V2_HISTORY_REL = (
    BASE_REL
    / "multihazard_histories/H3_weather_conditioned_311_history_v2"
)

EXPECTED_TARGET_SHAPE = (53, 484, 1)
EXPECTED_HISTORY_SHAPE = (53, 484, 12, 1)
EXPECTED_HISTORY_MASK_SHAPE = (53, 484, 12, 1)

EXPECTED_VALID_GRAPH_TIME_POSITIONS = 558
EXPECTED_UNAVAILABLE_GRAPH_TIME_POSITIONS = 78
EXPECTED_VALID_CELLS = 270_072
EXPECTED_UNAVAILABLE_CELLS = 37_752

FIRST_SOURCE_MONTH = pd.Period("2022-01", freq="M")
LAST_FULLY_OBSERVED_SOURCE_MONTH = pd.Period("2026-04", freq="M")
PARTIAL_MASKED_SOURCE_MONTH = pd.Period("2026-05", freq="M")

STRUCTURAL_FILES = (
    "node_index.parquet",
    "graph_sample_index.parquet",
    "history_time_index.parquet",
    "history_source_index.parquet",
)

FORBIDDEN_STRUCTURAL_SEMANTIC_TOKENS = (
    "H3_winter_311_v1",
    "h3_winter_311_exact_burden",
    "H3_winter_311_history_v1",
)


class HistoryBuildError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Build frozen exact autoregressive history for H3 v2."
    )
    p.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root. Auto-detected when omitted.",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Output directory. Default: {H3_V2_HISTORY_REL}",
    )
    return p.parse_args()


def detect_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / "urban_graph_benchmark").exists():
            raise HistoryBuildError(f"Invalid --root: {root}")
        return root

    here = Path(__file__).resolve()
    for candidate in (here.parents[3], Path.cwd().resolve()):
        if (
            (candidate / "urban_graph_benchmark").exists()
            and (candidate / BASE_REL).exists()
        ):
            return candidate
    raise HistoryBuildError(
        "Could not auto-detect repository root. Pass --root explicitly."
    )


def resolve_under_root(root: Path, value: Path | None, default_rel: Path) -> Path:
    p = default_rel if value is None else value
    p = p.expanduser()
    return p.resolve() if p.is_absolute() else (root / p).resolve()


def relpath(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve()))
    except ValueError:
        return str(path.resolve())


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def json_load(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def verify_sha256_manifest(directory: Path) -> dict[str, str]:
    manifest = directory / "SHA256SUMS"
    if not manifest.exists():
        raise HistoryBuildError(f"Missing SHA256SUMS: {manifest}")

    verified: dict[str, str] = {}
    for raw in manifest.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            expected, rel = line.split(maxsplit=1)
        except ValueError as exc:
            raise HistoryBuildError(
                f"Malformed SHA256SUMS line: {raw!r}"
            ) from exc

        rel = rel.lstrip("* ").strip()
        p = directory / rel
        if not p.exists():
            raise HistoryBuildError(
                f"Manifest references missing file: {p}"
            )
        actual = sha256_file(p)
        if actual != expected:
            raise HistoryBuildError(
                f"SHA256 mismatch:\n"
                f"  {p}\n"
                f"  expected={expected}\n"
                f"  actual  ={actual}"
            )
        verified[rel] = actual
    return verified


def safe_make_temp_dir(final_dir: Path) -> Path:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        raise HistoryBuildError(
            f"Refusing to overwrite existing H3-v2 history:\n  {final_dir}"
        )
    return Path(
        tempfile.mkdtemp(
            prefix=f".{final_dir.name}.tmp.",
            dir=str(final_dir.parent),
        )
    )


def atomic_publish(tmp_dir: Path, final_dir: Path) -> None:
    if not tmp_dir.exists():
        raise HistoryBuildError(
            f"Staged history directory disappeared:\n  {tmp_dir}"
        )
    if final_dir.exists():
        raise HistoryBuildError(
            f"Refusing to overwrite existing H3-v2 history:\n  {final_dir}"
        )
    os.replace(tmp_dir, final_dir)


def normalize_period(value: Any, label: str) -> pd.Period:
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    if pd.isna(value):
        raise HistoryBuildError(f"{label} is null.")
    try:
        return pd.Period(str(value)[:7], freq="M")
    except Exception as exc:
        raise HistoryBuildError(
            f"Could not parse {label} as YYYY-MM: {value!r}"
        ) from exc


def validate_axes_and_targets(
    h3_v1_target: Path,
    h3_v2_target: Path,
    h3_v1_history: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    v1_nodes = pd.read_parquet(h3_v1_target / "node_index.parquet")
    v2_nodes = pd.read_parquet(h3_v2_target / "node_index.parquet")
    hist_nodes = pd.read_parquet(h3_v1_history / "node_index.parquet")

    v1_graph = pd.read_parquet(h3_v1_target / "graph_sample_index.parquet")
    v2_graph = pd.read_parquet(h3_v2_target / "graph_sample_index.parquet")
    hist_graph = pd.read_parquet(
        h3_v1_history / "graph_sample_index.parquet"
    )

    if not v1_nodes.equals(v2_nodes):
        raise HistoryBuildError(
            "H3-v2 node axis differs from frozen H3-v1 target."
        )
    if not v1_nodes.equals(hist_nodes):
        raise HistoryBuildError(
            "Frozen H3-v1 history node axis differs from H3-v1 target."
        )
    if not v1_graph.equals(v2_graph):
        raise HistoryBuildError(
            "H3-v2 graph axis differs from frozen H3-v1 target."
        )
    if not v1_graph.equals(hist_graph):
        raise HistoryBuildError(
            "Frozen H3-v1 history graph axis differs from H3-v1 target."
        )

    if v1_nodes["internal_node_index"].astype(int).tolist() != list(range(484)):
        raise HistoryBuildError("Node axis is not exactly 0..483.")
    if v1_graph["graph_index"].astype(int).tolist() != list(range(53)):
        raise HistoryBuildError("Graph axis is not exactly 0..52.")

    v1_targets = np.load(
        h3_v1_target / "targets.npy",
        allow_pickle=False,
    )
    v1_target_mask = np.load(
        h3_v1_target / "target_mask.npy",
        allow_pickle=False,
    )
    v2_targets = np.load(
        h3_v2_target / "targets.npy",
        allow_pickle=False,
    )
    v2_target_mask = np.load(
        h3_v2_target / "target_mask.npy",
        allow_pickle=False,
    )
    v1_history_values = np.load(
        h3_v1_history / "history_values.npy",
        allow_pickle=False,
    )
    v1_history_mask = np.load(
        h3_v1_history / "history_observed_mask.npy",
        allow_pickle=False,
    )

    for label, arr in (
        ("H3-v1 target", v1_targets),
        ("H3-v2 target", v2_targets),
        ("H3-v1 target mask", v1_target_mask),
        ("H3-v2 target mask", v2_target_mask),
    ):
        if arr.shape != EXPECTED_TARGET_SHAPE:
            raise HistoryBuildError(
                f"{label} shape {arr.shape} != {EXPECTED_TARGET_SHAPE}"
            )

    if v1_targets.dtype != np.float32 or v2_targets.dtype != np.float32:
        raise HistoryBuildError("H3 target arrays must be float32.")
    if v1_target_mask.dtype != np.bool_ or v2_target_mask.dtype != np.bool_:
        raise HistoryBuildError("H3 target masks must be bool.")
    if not np.array_equal(v1_target_mask, v2_target_mask):
        raise HistoryBuildError(
            "H3-v2 target mask differs from H3-v1."
        )

    if v1_history_values.shape != EXPECTED_HISTORY_SHAPE:
        raise HistoryBuildError(
            f"H3-v1 history shape {v1_history_values.shape} != "
            f"{EXPECTED_HISTORY_SHAPE}"
        )
    if v1_history_mask.shape != EXPECTED_HISTORY_MASK_SHAPE:
        raise HistoryBuildError(
            f"H3-v1 history mask shape {v1_history_mask.shape} != "
            f"{EXPECTED_HISTORY_MASK_SHAPE}"
        )
    if v1_history_values.dtype != np.float32:
        raise HistoryBuildError("H3-v1 history values are not float32.")
    if v1_history_mask.dtype != np.bool_:
        raise HistoryBuildError("H3-v1 history mask is not bool.")

    return (
        v1_nodes,
        v1_graph,
        pd.read_parquet(h3_v1_history / "history_time_index.parquet"),
        pd.read_parquet(h3_v1_history / "history_source_index.parquet"),
        v1_targets,
        v1_target_mask,
        v2_targets,
        v2_target_mask,
        v1_history_values,
        v1_history_mask,
    )


def ensure_structural_tables_semantically_generic(
    history_time_index: pd.DataFrame,
    history_source_index: pd.DataFrame,
) -> None:
    """
    Refuse to copy a structural parquet if it embeds the old H3-v1 semantic
    artifact names. Structural month/index mappings are reusable; semantic
    labels are not.
    """
    for table_name, df in (
        ("history_time_index.parquet", history_time_index),
        ("history_source_index.parquet", history_source_index),
    ):
        for col in df.columns:
            s = df[col]
            if not (
                pd.api.types.is_object_dtype(s.dtype)
                or isinstance(s.dtype, pd.StringDtype)
            ):
                continue
            values = s.dropna().astype(str)
            for token in FORBIDDEN_STRUCTURAL_SEMANTIC_TOKENS:
                hit = values.str.contains(token, regex=False)
                if bool(hit.any()):
                    examples = values.loc[hit].head(10).tolist()
                    raise HistoryBuildError(
                        f"{table_name} embeds old H3-v1 semantic token "
                        f"{token!r}; refusing byte-for-byte reuse. "
                        f"Examples={examples}"
                    )


def build_graph_month_lookup(graph: pd.DataFrame) -> dict[pd.Period, int]:
    if "target_period_month" not in graph.columns:
        raise HistoryBuildError(
            "graph_sample_index lacks target_period_month."
        )
    lookup: dict[pd.Period, int] = {}
    for row in graph.itertuples(index=False):
        month = normalize_period(
            getattr(row, "target_period_month"),
            "target_period_month",
        )
        gi = int(getattr(row, "graph_index"))
        if month in lookup:
            raise HistoryBuildError(
                f"Duplicate target month in graph axis: {month}"
            )
        lookup[month] = gi
    return lookup


def derive_available_graph_positions(
    history_mask: np.ndarray,
) -> np.ndarray:
    """
    H3 history availability must be all-node/all-feature at a graph-position:
    either all 484 node cells are observed or all are unavailable.
    """
    mask3 = history_mask[:, :, :, 0]
    all_true = mask3.all(axis=1)
    all_false = (~mask3).all(axis=1)
    mixed = ~(all_true | all_false)
    if bool(mixed.any()):
        coords = np.argwhere(mixed)
        raise HistoryBuildError(
            "H3-v1 history contains partially observed graph-position masks; "
            f"first mixed positions={coords[:20].tolist()}"
        )
    return all_true


def verify_time_index_contract(
    graph: pd.DataFrame,
    history_time_index: pd.DataFrame,
    available_gp: np.ndarray,
) -> dict[str, Any]:
    required = {
        "graph_index",
        "history_position",
        "nominal_source_period_month",
    }
    missing = required - set(history_time_index.columns)
    if missing:
        raise HistoryBuildError(
            f"history_time_index missing columns: {sorted(missing)}"
        )

    if len(history_time_index) != 53 * 12:
        raise HistoryBuildError(
            f"history_time_index has {len(history_time_index)} rows, "
            "expected 636."
        )

    key_counts = (
        history_time_index.groupby(
            ["graph_index", "history_position"],
            dropna=False,
        )
        .size()
    )
    if not bool((key_counts == 1).all()) or len(key_counts) != 636:
        raise HistoryBuildError(
            "history_time_index is not one row per graph/history position."
        )

    if "history_cutoff_period_month" not in graph.columns:
        raise HistoryBuildError(
            "graph_sample_index lacks history_cutoff_period_month."
        )
    if "target_period_month" not in graph.columns:
        raise HistoryBuildError(
            "graph_sample_index lacks target_period_month."
        )

    graph_by_idx = graph.set_index("graph_index", drop=False)
    valid_positions = 0
    unavailable_positions = 0

    for row in history_time_index.itertuples(index=False):
        gi = int(getattr(row, "graph_index"))
        hp = int(getattr(row, "history_position"))
        if not (0 <= gi < 53 and 0 <= hp < 12):
            raise HistoryBuildError(
                f"Invalid history key graph={gi}, position={hp}"
            )

        available = bool(available_gp[gi, hp])
        source_month = normalize_period(
            getattr(row, "nominal_source_period_month"),
            "nominal_source_period_month",
        )

        target_month = normalize_period(
            graph_by_idx.loc[gi, "target_period_month"],
            "target_period_month",
        )
        cutoff_month = normalize_period(
            graph_by_idx.loc[gi, "history_cutoff_period_month"],
            "history_cutoff_period_month",
        )

        if available:
            valid_positions += 1
            if source_month < FIRST_SOURCE_MONTH:
                raise HistoryBuildError(
                    f"Available H3 history source precedes Jan-2022: "
                    f"graph={gi}, hp={hp}, source={source_month}"
                )
            if source_month > LAST_FULLY_OBSERVED_SOURCE_MONTH:
                raise HistoryBuildError(
                    f"Available H3 history source exceeds Apr-2026: "
                    f"graph={gi}, hp={hp}, source={source_month}"
                )
            if not (source_month <= cutoff_month < target_month):
                raise HistoryBuildError(
                    "Causality violation: "
                    f"graph={gi}, hp={hp}, source={source_month}, "
                    f"cutoff={cutoff_month}, target={target_month}"
                )
        else:
            unavailable_positions += 1

    if valid_positions != EXPECTED_VALID_GRAPH_TIME_POSITIONS:
        raise HistoryBuildError(
            f"Valid graph-time positions={valid_positions}, expected "
            f"{EXPECTED_VALID_GRAPH_TIME_POSITIONS}"
        )
    if unavailable_positions != EXPECTED_UNAVAILABLE_GRAPH_TIME_POSITIONS:
        raise HistoryBuildError(
            f"Unavailable graph-time positions={unavailable_positions}, "
            f"expected {EXPECTED_UNAVAILABLE_GRAPH_TIME_POSITIONS}"
        )

    per_graph = available_gp.sum(axis=1).astype(int)
    if int(per_graph[0]) != 0:
        raise HistoryBuildError(
            f"graph 0 valid history months={per_graph[0]}, expected 0"
        )
    if int(per_graph[1]) != 1:
        raise HistoryBuildError(
            f"graph 1 valid history months={per_graph[1]}, expected 1"
        )
    if not bool((per_graph[12:] == 12).all()):
        bad = np.flatnonzero(per_graph[12:] != 12) + 12
        raise HistoryBuildError(
            f"Graphs >=12 without 12 valid history months: "
            f"{bad.tolist()}"
        )

    return {
        "valid_graph_time_positions": valid_positions,
        "unavailable_pre_source_graph_time_positions": unavailable_positions,
        "graph_0_valid_history_months": int(per_graph[0]),
        "graph_1_valid_history_months": int(per_graph[1]),
        "graph_12_and_later_valid_history_months": 12,
    }


def prove_v1_history_mapping_and_build_v2(
    graph: pd.DataFrame,
    history_time_index: pd.DataFrame,
    v1_targets: np.ndarray,
    v1_target_mask: np.ndarray,
    v2_targets: np.ndarray,
    v2_target_mask: np.ndarray,
    v1_history_values: np.ndarray,
    v1_history_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    graph_lookup = build_graph_month_lookup(graph)
    available_gp = derive_available_graph_positions(v1_history_mask)

    time_lookup = (
        history_time_index.set_index(
            ["graph_index", "history_position"],
            verify_integrity=True,
        )
    )

    v2_history = np.full(
        EXPECTED_HISTORY_SHAPE,
        np.nan,
        dtype=np.float32,
    )
    v2_history_mask = v1_history_mask.copy()

    checked_positions = 0
    checked_cells = 0
    changed_cells = 0
    absolute_delta_sum = 0.0
    signed_delta_sum = 0.0

    for gi in range(53):
        for hp in range(12):
            available = bool(available_gp[gi, hp])

            if not available:
                if not np.isnan(v1_history_values[gi, :, hp, 0]).all():
                    raise HistoryBuildError(
                        f"Unavailable H3-v1 history position has non-NaN "
                        f"values: graph={gi}, hp={hp}"
                    )
                continue

            row = time_lookup.loc[(gi, hp)]
            source_month = normalize_period(
                row["nominal_source_period_month"],
                "nominal_source_period_month",
            )

            source_gi = graph_lookup.get(source_month)
            if source_gi is None:
                raise HistoryBuildError(
                    f"Available history source month {source_month} is absent "
                    "from H3 target graph axis."
                )

            if not bool(v1_target_mask[source_gi, :, 0].all()):
                raise HistoryBuildError(
                    f"H3-v1 source target month {source_month} is not fully "
                    "observed."
                )
            if not bool(v2_target_mask[source_gi, :, 0].all()):
                raise HistoryBuildError(
                    f"H3-v2 source target month {source_month} is not fully "
                    "observed."
                )

            expected_v1 = v1_targets[source_gi, :, 0]
            actual_v1_history = v1_history_values[gi, :, hp, 0]

            if not np.array_equal(actual_v1_history, expected_v1):
                diff = np.flatnonzero(actual_v1_history != expected_v1)
                raise HistoryBuildError(
                    "Frozen H3-v1 history is not an exact autoregressive copy "
                    f"of H3-v1 target at graph={gi}, hp={hp}, "
                    f"source={source_month}; first node diffs="
                    f"{diff[:20].tolist()}"
                )

            replacement = v2_targets[source_gi, :, 0]
            v2_history[gi, :, hp, 0] = replacement

            delta = replacement.astype(np.float64) - expected_v1.astype(
                np.float64
            )
            changed_cells += int(np.count_nonzero(delta))
            absolute_delta_sum += float(np.abs(delta).sum())
            signed_delta_sum += float(delta.sum())

            checked_positions += 1
            checked_cells += 484

    if checked_positions != EXPECTED_VALID_GRAPH_TIME_POSITIONS:
        raise HistoryBuildError(
            f"Checked history positions={checked_positions}, expected "
            f"{EXPECTED_VALID_GRAPH_TIME_POSITIONS}"
        )
    if checked_cells != EXPECTED_VALID_CELLS:
        raise HistoryBuildError(
            f"Checked history cells={checked_cells}, expected "
            f"{EXPECTED_VALID_CELLS}"
        )

    if not np.isfinite(v2_history[v2_history_mask]).all():
        raise HistoryBuildError(
            "Built H3-v2 history has non-finite values where observed."
        )
    if not np.isnan(v2_history[~v2_history_mask]).all():
        raise HistoryBuildError(
            "Built H3-v2 history has non-NaN values where unavailable."
        )

    valid_cells = int(v2_history_mask.sum())
    unavailable_cells = int((~v2_history_mask).sum())

    if valid_cells != EXPECTED_VALID_CELLS:
        raise HistoryBuildError(
            f"History valid cells={valid_cells}, expected "
            f"{EXPECTED_VALID_CELLS}"
        )
    if unavailable_cells != EXPECTED_UNAVAILABLE_CELLS:
        raise HistoryBuildError(
            f"History unavailable cells={unavailable_cells}, expected "
            f"{EXPECTED_UNAVAILABLE_CELLS}"
        )

    mapping_audit = {
        "v1_history_exactly_reconstructs_v1_target_at_every_observed_position": True,
        "v2_history_exactly_uses_v2_target_at_same_source_positions": True,
        "checked_graph_time_positions": checked_positions,
        "checked_cells": checked_cells,
        "valid_cells": valid_cells,
        "unavailable_cells": unavailable_cells,
        "changed_history_cells_relative_to_v1": changed_cells,
        "absolute_count_delta_across_repeated_history_occurrences": absolute_delta_sum,
        "signed_count_delta_across_repeated_history_occurrences": signed_delta_sum,
    }

    return v2_history, v2_history_mask, mapping_audit


def copy_structural_files(
    h3_v1_history: Path,
    tmp_out: Path,
) -> dict[str, str]:
    copied: dict[str, str] = {}
    for name in STRUCTURAL_FILES:
        src = h3_v1_history / name
        if not src.exists():
            raise HistoryBuildError(
                f"Missing frozen H3-v1 history structural file: {src}"
            )
        dst = tmp_out / name
        shutil.copy2(src, dst)
        src_sha = sha256_file(src)
        dst_sha = sha256_file(dst)
        if src_sha != dst_sha:
            raise HistoryBuildError(
                f"Structural file changed during copy: {name}"
            )
        copied[name] = dst_sha
    return copied


def make_history_contract(
    availability: dict[str, Any],
) -> dict[str, Any]:
    return {
        "artifact_type": "exact_autoregressive_history",
        "hazard_task_id": "H3",
        "history_schema_version": "h3_weather_conditioned_311_history_v2",
        "feature": {
            "feature_index": 0,
            "feature_name": "h3_weather_conditioned_311_exact_burden",
            "semantic_definition": (
                "Exact prior-month H3 weather-conditioned winter "
                "surface-condition / snow-removal reported municipal burden"
            ),
            "source_target_release": "H3_weather_conditioned_311_v2",
            "transformation": "none",
            "units": "monthly reported request count per canonical tract",
            "source_target_semantics": {
                "snow_removal": "retained directly",
                "slippery_surface": (
                    "retained iff exact request-time ERA5-Land 2 m air "
                    "temperature is strictly below 0 degC"
                ),
            },
        },
        "temporal_semantics": {
            "causality_rule": (
                "source_month <= history_cutoff_month < target_month"
            ),
            "first_observed_h3_source_month": "2022-01",
            "last_fully_observed_h3_source_month": "2026-04",
            "partial_masked_h3_month": "2026-05",
            "pre_source_policy": {
                "interpretation": (
                    "unavailable; explicitly not an observed zero"
                ),
                "observed_mask": False,
                "stored_value": "NaN",
            },
            "source_month_field": "nominal_source_period_month",
            "source_time_index_origin": (
                "frozen H3_winter_311_history_v1 structural time/index "
                "mapping, itself derived from the authoritative G2.2 "
                "history_time_index"
            ),
        },
        "tensor_contract": {
            "axis_order": [
                "graph_index",
                "internal_node_index",
                "history_position",
                "feature_index",
            ],
            "history_values_shape": list(EXPECTED_HISTORY_SHAPE),
            "history_values_dtype": "float32",
            "history_observed_mask_shape": list(
                EXPECTED_HISTORY_MASK_SHAPE
            ),
            "history_observed_mask_dtype": "bool",
            "history_positions_per_graph": 12,
        },
        "availability_contract": {
            **availability,
            "valid_cells": EXPECTED_VALID_CELLS,
            "unavailable_cells": EXPECTED_UNAVAILABLE_CELLS,
        },
        "compatibility": {
            "same_graph_axis_as_h3_v1_history": True,
            "same_node_axis_as_h3_v1_history": True,
            "same_history_time_index_as_h3_v1_history": True,
            "same_history_source_index_as_h3_v1_history": True,
            "same_availability_mask_as_h3_v1_history": True,
            "reason": (
                "H3-v2 changes target values but not the source availability "
                "window or canonical graph/node/history alignment."
            ),
        },
        "scientific_distinction": {
            "legacy_feature_replaced": False,
            "legacy_g22_snow_winter_requests": (
                "A separate historical contextual feature produced by the "
                "legacy heuristic Montreal-311 thematic classifier."
            ),
            "this_artifact": (
                "Exact autoregressive history derived from the frozen "
                "weather-conditioned H3-v2 target ontology."
            ),
            "intended_use": (
                "Monthly compatibility / autoregressive H3 context. This "
                "artifact does not define the later 48-hour operational "
                "forecast history design."
            ),
        },
    }


def make_source_provenance(
    root: Path,
    h3_v1_target: Path,
    h3_v2_target: Path,
    h3_v1_history: Path,
    structural_hashes: dict[str, str],
) -> dict[str, Any]:
    return {
        "builder": {
            "script_version": SCRIPT_VERSION,
            "script_path": relpath(Path(__file__), root),
            "script_sha256": sha256_file(Path(__file__).resolve()),
            "built_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        "frozen_source_target": {
            "artifact_id": "H3_weather_conditioned_311_v2",
            "path": relpath(h3_v2_target, root),
            "sha256sums_sha256": sha256_file(
                h3_v2_target / "SHA256SUMS"
            ),
        },
        "mapping_proof_reference_target": {
            "artifact_id": "H3_winter_311_v1",
            "path": relpath(h3_v1_target, root),
            "role": (
                "Used only to prove that the frozen v1 history structural "
                "mapping exactly reproduces the corresponding v1 target "
                "months before substituting H3-v2 values."
            ),
            "sha256sums_sha256": sha256_file(
                h3_v1_target / "SHA256SUMS"
            ),
        },
        "structural_template": {
            "artifact_id": "H3_winter_311_history_v1",
            "path": relpath(h3_v1_history, root),
            "sha256sums_sha256": sha256_file(
                h3_v1_history / "SHA256SUMS"
            ),
            "byte_copied_structural_files": structural_hashes,
            "semantic_token_scan_passed": True,
        },
    }


def write_release_md(
    path: Path,
    mapping_audit: dict[str, Any],
) -> None:
    path.write_text(
        f"""# H3 weather-conditioned 311 exact autoregressive history v2

**Status:** FROZEN  
**Source target:** `H3_weather_conditioned_311_v2`  
**Shape:** `53 × 484 × 12 × 1`  
**Observed history cells:** {EXPECTED_VALID_CELLS:,}  
**Unavailable pre-source cells:** {EXPECTED_UNAVAILABLE_CELLS:,}

## Definition

For every graph month and every causal history position, this artifact stores
the exact corresponding monthly H3-v2 target count for the same census tract.

The history is not independently reclassified from raw 311 data. It is an
exact temporal view of the already frozen and independently audited H3-v2
target.

## Causality

Every observed history source month satisfies:

`source_month <= history_cutoff_month < target_month`

H3 begins in January 2022. Earlier positions are unavailable and are represented
as `NaN` with `history_observed_mask=False`; they are not interpreted as zeros.

May 2026 is the partially observed/masked H3 target month and is never used as
a history source. The latest source month used is April 2026.

## Structural compatibility

The graph axis, node axis, history-time index, history-source index, and
availability mask are inherited exactly from frozen
`H3_winter_311_history_v1`.

Before reuse, the builder proved that every observed H3-v1 history value was
exactly equal to the corresponding frozen H3-v1 target value. It then replaced
those values with the corresponding frozen H3-v2 target values at the same
causal source positions.

Observed graph-time positions verified: {mapping_audit["checked_graph_time_positions"]:,}  
Observed cells verified: {mapping_audit["checked_cells"]:,}  
History cells changed relative to v1: {mapping_audit["changed_history_cells_relative_to_v1"]:,}

## Scope

This is a monthly compatibility artifact. It does **not** freeze the history
design for the planned 48-hour operational forecasting system.
""",
        encoding="utf-8",
    )


def write_sha256sums(directory: Path) -> None:
    rows = []
    for p in sorted(directory.rglob("*")):
        if not p.is_file():
            continue
        rel = str(p.relative_to(directory))
        if rel == "SHA256SUMS":
            continue
        rows.append((sha256_file(p), rel))

    (directory / "SHA256SUMS").write_text(
        "".join(f"{digest}  {rel}\n" for digest, rel in rows),
        encoding="utf-8",
    )


def final_verify(
    out_dir: Path,
    expected_history: np.ndarray,
    expected_mask: np.ndarray,
    structural_hashes: dict[str, str],
) -> dict[str, Any]:
    manifest = verify_sha256_manifest(out_dir)

    actual_history = np.load(
        out_dir / "history_values.npy",
        allow_pickle=False,
    )
    actual_mask = np.load(
        out_dir / "history_observed_mask.npy",
        allow_pickle=False,
    )

    if not np.array_equal(
        actual_history[expected_mask],
        expected_history[expected_mask],
    ):
        raise HistoryBuildError(
            "Published H3-v2 history values differ from staged values."
        )
    if not np.array_equal(actual_mask, expected_mask):
        raise HistoryBuildError(
            "Published H3-v2 history mask differs from staged mask."
        )
    if not np.isnan(actual_history[~actual_mask]).all():
        raise HistoryBuildError(
            "Published unavailable H3-v2 history values are not NaN."
        )

    for name, expected_sha in structural_hashes.items():
        actual_sha = sha256_file(out_dir / name)
        if actual_sha != expected_sha:
            raise HistoryBuildError(
                f"Published structural file differs: {name}"
            )

    return {
        "sha256_covered_files": len(manifest),
        "history_shape": list(actual_history.shape),
        "valid_cells": int(actual_mask.sum()),
        "unavailable_cells": int((~actual_mask).sum()),
    }


def main() -> int:
    args = parse_args()
    root = detect_root(args.root)

    h3_v1_target = root / H3_V1_TARGET_REL
    h3_v2_target = root / H3_V2_TARGET_REL
    h3_v1_history = root / H3_V1_HISTORY_REL
    h3_v2_history = resolve_under_root(
        root,
        args.output,
        H3_V2_HISTORY_REL,
    )

    print("=" * 76)
    print("H3 WEATHER-CONDITIONED 311 HISTORY v2")
    print("=" * 76)
    print(f"root:          {root}")
    print(f"H3 v1 target: {h3_v1_target}")
    print(f"H3 v2 target: {h3_v2_target}")
    print(f"H3 v1 history:{h3_v1_history}")
    print(f"H3 v2 history:{h3_v2_history}")

    tmp_out: Path | None = None

    try:
        print("\n[1/8] Verifying all frozen input manifests...")
        v1_target_hashes_before = verify_sha256_manifest(h3_v1_target)
        v2_target_hashes_before = verify_sha256_manifest(h3_v2_target)
        v1_history_hashes_before = verify_sha256_manifest(h3_v1_history)
        print(
            f"[PASS] H3-v1 target={len(v1_target_hashes_before)} files; "
            f"H3-v2 target={len(v2_target_hashes_before)} files; "
            f"H3-v1 history={len(v1_history_hashes_before)} files"
        )

        print("\n[2/8] Loading and validating axes/tensors...")
        (
            nodes,
            graph,
            history_time_index,
            history_source_index,
            v1_targets,
            v1_target_mask,
            v2_targets,
            v2_target_mask,
            v1_history_values,
            v1_history_mask,
        ) = validate_axes_and_targets(
            h3_v1_target,
            h3_v2_target,
            h3_v1_history,
        )
        print("[PASS] target/history axes and tensor contracts align")

        print("\n[3/8] Validating reusable structural history tables...")
        ensure_structural_tables_semantically_generic(
            history_time_index,
            history_source_index,
        )
        available_gp = derive_available_graph_positions(v1_history_mask)
        availability = verify_time_index_contract(
            graph,
            history_time_index,
            available_gp,
        )
        print(
            f"[PASS] causal history axis; "
            f"valid graph-time positions="
            f"{availability['valid_graph_time_positions']}"
        )

        print("\n[4/8] Proving v1 mapping and deriving H3-v2 history...")
        (
            v2_history_values,
            v2_history_mask,
            mapping_audit,
        ) = prove_v1_history_mapping_and_build_v2(
            graph,
            history_time_index,
            v1_targets,
            v1_target_mask,
            v2_targets,
            v2_target_mask,
            v1_history_values,
            v1_history_mask,
        )
        print(
            "[PASS] every observed H3-v1 history cell exactly maps to its "
            "H3-v1 source target"
        )
        print(
            f"[PASS] H3-v2 history built from frozen H3-v2 target; "
            f"changed cells vs v1="
            f"{mapping_audit['changed_history_cells_relative_to_v1']:,}"
        )

        print("\n[5/8] Writing staged frozen history artifact...")
        tmp_out = safe_make_temp_dir(h3_v2_history)

        structural_hashes = copy_structural_files(
            h3_v1_history,
            tmp_out,
        )

        np.save(
            tmp_out / "history_values.npy",
            v2_history_values,
            allow_pickle=False,
        )
        np.save(
            tmp_out / "history_observed_mask.npy",
            v2_history_mask,
            allow_pickle=False,
        )

        history_contract = make_history_contract(availability)
        json_dump(
            tmp_out / "history_contract.json",
            history_contract,
        )

        source_provenance = make_source_provenance(
            root,
            h3_v1_target,
            h3_v2_target,
            h3_v1_history,
            structural_hashes,
        )
        json_dump(
            tmp_out / "source_provenance.json",
            source_provenance,
        )

        audit = {
            "status": "PASS_FROZEN_EXACT_AUTOREGRESSIVE_HISTORY",
            "script_version": SCRIPT_VERSION,
            "source_target_release": "H3_weather_conditioned_311_v2",
            "tensor_shape": list(v2_history_values.shape),
            "mask_shape": list(v2_history_mask.shape),
            "history_values_dtype": str(v2_history_values.dtype),
            "history_observed_mask_dtype": str(v2_history_mask.dtype),
            "availability": {
                **availability,
                "valid_cells": int(v2_history_mask.sum()),
                "unavailable_cells": int((~v2_history_mask).sum()),
            },
            "mapping_proof": mapping_audit,
            "causality": {
                "all_available_sources_at_or_before_cutoff": True,
                "all_available_cutoffs_strictly_before_target": True,
                "all_available_sources_strictly_before_target": True,
                "first_source_month": "2022-01",
                "last_source_month": "2026-04",
                "partial_2026_05_used_as_source": False,
            },
            "immutability": {
                "h3_v1_target_modified": False,
                "h3_v2_target_modified": False,
                "h3_v1_history_modified": False,
            },
        }
        json_dump(tmp_out / "audit.json", audit)

        write_release_md(
            tmp_out / "RELEASE.md",
            mapping_audit,
        )
        print("[PASS] staged history values, mask, contracts, and provenance")

        print("\n[6/8] Writing and verifying SHA256SUMS...")
        write_sha256sums(tmp_out)
        staged = final_verify(
            tmp_out,
            v2_history_values,
            v2_history_mask,
            structural_hashes,
        )
        print(
            f"[PASS] staged release verifies "
            f"{staged['sha256_covered_files']} files"
        )

        print("\n[7/8] Re-verifying all frozen inputs are unchanged...")
        if v1_target_hashes_before != verify_sha256_manifest(h3_v1_target):
            raise HistoryBuildError("H3-v1 target changed during build.")
        if v2_target_hashes_before != verify_sha256_manifest(h3_v2_target):
            raise HistoryBuildError("H3-v2 target changed during build.")
        if v1_history_hashes_before != verify_sha256_manifest(h3_v1_history):
            raise HistoryBuildError("H3-v1 history changed during build.")
        print("[PASS] all source frozen artifacts remain byte-identical")

        print("\n[8/8] Publishing H3-v2 history atomically...")
        atomic_publish(tmp_out, h3_v2_history)
        tmp_out = None

        final = final_verify(
            h3_v2_history,
            v2_history_values,
            v2_history_mask,
            structural_hashes,
        )
        print("[PASS] H3-v2 history published and re-verified")

        print("\n" + "=" * 76)
        print("PASS — H3 v2 EXACT AUTOREGRESSIVE HISTORY FROZEN")
        print("=" * 76)
        print(f"History release:\n  {h3_v2_history}")
        print()
        print(
            f"Shape: {tuple(final['history_shape'])}; "
            f"valid cells={final['valid_cells']:,}; "
            f"unavailable={final['unavailable_cells']:,}"
        )
        print(
            "V1->V2 changed repeated history cells: "
            f"{mapping_audit['changed_history_cells_relative_to_v1']:,}"
        )
        print()
        print(
            "Next gate: "
            "10_validate_h3_weather_conditioned_runtime_contract_v2.py"
        )
        return 0

    except Exception as exc:
        print("\n" + "=" * 76, file=sys.stderr)
        print(
            "HISTORY BUILD FAILED — NO EXISTING ARTIFACT WAS MODIFIED",
            file=sys.stderr,
        )
        print("=" * 76, file=sys.stderr)
        print(str(exc), file=sys.stderr)
        if tmp_out is not None and tmp_out.exists():
            shutil.rmtree(tmp_out, ignore_errors=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
