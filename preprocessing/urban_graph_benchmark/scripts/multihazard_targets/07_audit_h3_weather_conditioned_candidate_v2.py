#!/usr/bin/env python3
"""
Independent scientific audit for H3 weather-conditioned Montréal 311 candidate v2.

This script is deliberately separate from
06_build_h3_weather_conditioned_candidate_v2.py.

It does NOT trust the candidate's `retained_v2` decisions or target tensor.
Instead it independently:

1. Verifies frozen H3 v1 SHA256SUMS before and after the audit.
2. Verifies the candidate and forensic artifacts exist and are structurally sane.
3. Verifies the forensic request table corresponds exactly to the frozen-v1
   assigned-request cohort.
4. Recomputes exact request-time ERA5-Land 2 m temperature directly from the
   raw hourly ARCO files after America/Toronto -> UTC conversion.
5. Re-derives the v2 retention rule independently:
      - Opération déneigement: retain
      - Trottoir glissant / Chaussée glissante: retain iff exact t2m < 0 C
      - May 2026: fully masked / excluded from target adjudication
6. Reconstructs the full 53 x 484 candidate target independently and requires
   exact equality with the built candidate.
7. Quantifies exact-time vs preceding-3h / preceding-6h sensitivity without
   changing the primary target.
8. Produces a standalone audit report and diagnostic tables.

No frozen H3-v1 artifact and no H3-v2 candidate artifact is modified.

Expected repository location
----------------------------
urban_graph_benchmark/scripts/multihazard_targets/
    07_audit_h3_weather_conditioned_candidate_v2.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


SCRIPT_VERSION = "1.0.0"

TZ_MONTREAL = "America/Toronto"
FREEZING_THRESHOLD_C = 0.0

H3_CATEGORIES = (
    "Opération déneigement",
    "Trottoir glissant",
    "Chaussée glissante",
)
SNOW_REMOVAL_CATEGORY = "Opération déneigement"
SLIPPERY_CATEGORIES = (
    "Trottoir glissant",
    "Chaussée glissante",
)

FIRST_TARGET_MONTH = pd.Period("2022-01", freq="M")
LAST_TARGET_MONTH = pd.Period("2026-05", freq="M")
LAST_FULLY_OBSERVED_MONTH = pd.Period("2026-04", freq="M")
PARTIAL_MASKED_MONTH = pd.Period("2026-05", freq="M")

EXPECTED_SHAPE = (53, 484, 1)

BASE_REL = Path("data/ville_ai_unified_484_v0_ugnnv2")
V1_TARGET_REL = BASE_REL / "multihazard_targets/H3_winter_311_v1"
V2_CANDIDATE_REL = (
    BASE_REL
    / "multihazard_targets/H3_weather_conditioned_311_candidate_v2"
)

ASSIGNED_REL = Path(
    "transformation/winter311_484_audit/winter311_assigned_requests.csv"
)
FORENSIC_REL = Path(
    "transformation/winter311_484_audit/h3_weather_conditioned_v2"
)
AUDIT_OUT_REL = Path(
    "transformation/winter311_484_audit/h3_weather_conditioned_v2_audit"
)
ERA5_RAW_REL = Path("data/external/era5_land/raw")


class AuditError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independent audit of H3 weather-conditioned candidate v2."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"Audit output directory. Default: {AUDIT_OUT_REL}",
    )
    parser.add_argument(
        "--temperature-tolerance-c",
        type=float,
        default=1e-6,
        help=(
            "Maximum absolute difference allowed between forensic and "
            "independently recomputed exact t2m values. Default: 1e-6 C."
        ),
    )
    return parser.parse_args()


def detect_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / "urban_graph_benchmark").exists():
            raise AuditError(f"Invalid --root: {root}")
        return root

    here = Path(__file__).resolve()
    candidates = [here.parents[3], Path.cwd().resolve()]
    for candidate in candidates:
        if (
            (candidate / "urban_graph_benchmark").exists()
            and (candidate / BASE_REL).exists()
        ):
            return candidate
    raise AuditError(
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


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def verify_sha256_manifest(directory: Path) -> dict[str, str]:
    manifest = directory / "SHA256SUMS"
    if not manifest.exists():
        raise AuditError(f"Missing frozen SHA256SUMS: {manifest}")

    verified: dict[str, str] = {}
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            expected, rel = line.split(maxsplit=1)
        except ValueError as exc:
            raise AuditError(f"Malformed SHA256SUMS line: {raw_line!r}") from exc
        rel = rel.lstrip("* ").strip()
        p = directory / rel
        if not p.exists():
            raise AuditError(f"Frozen manifest references missing file: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise AuditError(
                f"Frozen artifact hash mismatch:\n"
                f"  {p}\n"
                f"  expected={expected}\n"
                f"  actual  ={actual}"
            )
        verified[rel] = actual
    return verified


def normalize_month(value: Any) -> pd.Period:
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    if pd.isna(value):
        raise AuditError("Encountered null month.")
    return pd.Period(str(value)[:7], freq="M")


def safe_make_temp_dir(final_dir: Path) -> Path:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        raise AuditError(
            f"Refusing to overwrite existing audit directory:\n  {final_dir}"
        )
    return Path(
        tempfile.mkdtemp(
            prefix=f".{final_dir.name}.tmp.",
            dir=str(final_dir.parent),
        )
    )


def atomic_publish(tmp_dir: Path, final_dir: Path) -> None:
    if final_dir.exists():
        raise AuditError(f"Audit output appeared during run: {final_dir}")
    os.replace(tmp_dir, final_dir)


def load_axes_and_arrays(
    v1_dir: Path,
    candidate_dir: Path,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
    pd.DataFrame,
    pd.DataFrame,
    np.ndarray,
    np.ndarray,
]:
    required_v1 = [
        "node_index.parquet",
        "graph_sample_index.parquet",
        "targets.npy",
        "target_mask.npy",
    ]
    required_v2 = [
        "node_index.parquet",
        "graph_sample_index.parquet",
        "targets.npy",
        "target_mask.npy",
        "target_contract.json",
        "source_provenance.json",
        "audit.json",
    ]
    for name in required_v1:
        if not (v1_dir / name).exists():
            raise AuditError(f"Missing H3 v1 file: {v1_dir / name}")
    for name in required_v2:
        if not (candidate_dir / name).exists():
            raise AuditError(f"Missing H3 v2 candidate file: {candidate_dir / name}")

    v1_nodes = pd.read_parquet(v1_dir / "node_index.parquet")
    v1_graph = pd.read_parquet(v1_dir / "graph_sample_index.parquet")
    v1_targets = np.load(v1_dir / "targets.npy", allow_pickle=False)
    v1_mask = np.load(v1_dir / "target_mask.npy", allow_pickle=False)

    v2_nodes = pd.read_parquet(candidate_dir / "node_index.parquet")
    v2_graph = pd.read_parquet(candidate_dir / "graph_sample_index.parquet")
    v2_targets = np.load(candidate_dir / "targets.npy", allow_pickle=False)
    v2_mask = np.load(candidate_dir / "target_mask.npy", allow_pickle=False)

    for name, arr in [
        ("v1_targets", v1_targets),
        ("v1_mask", v1_mask),
        ("v2_targets", v2_targets),
        ("v2_mask", v2_mask),
    ]:
        if arr.shape != EXPECTED_SHAPE:
            raise AuditError(
                f"{name} shape {arr.shape} != expected {EXPECTED_SHAPE}"
            )

    if v1_targets.dtype != np.float32 or v2_targets.dtype != np.float32:
        raise AuditError("H3 v1/v2 targets must both be float32.")
    if v1_mask.dtype != np.bool_ or v2_mask.dtype != np.bool_:
        raise AuditError("H3 v1/v2 masks must both be bool.")

    if not v2_nodes.equals(v1_nodes):
        raise AuditError("Candidate node_index differs semantically from H3 v1.")
    if not v2_graph.equals(v1_graph):
        raise AuditError(
            "Candidate graph_sample_index differs semantically from H3 v1."
        )
    if not np.array_equal(v2_mask, v1_mask):
        raise AuditError("Candidate target mask differs from frozen H3 v1.")

    if not np.isfinite(v2_targets[v2_mask]).all():
        raise AuditError("Candidate contains non-finite values where mask=True.")
    if not np.isnan(v2_targets[~v2_mask]).all():
        raise AuditError("Candidate masked cells are not all NaN.")

    nodes = v1_nodes.sort_values("internal_node_index").reset_index(drop=True)
    graph = v1_graph.sort_values("graph_index").reset_index(drop=True)

    if nodes["internal_node_index"].tolist() != list(range(484)):
        raise AuditError("Canonical node axis is not exactly 0..483.")
    if graph["graph_index"].tolist() != list(range(53)):
        raise AuditError("Canonical graph axis is not exactly 0..52.")

    months = graph["target_period_month"].map(normalize_month)
    expected_months = list(
        pd.period_range(FIRST_TARGET_MONTH, LAST_TARGET_MONTH, freq="M")
    )
    if list(months) != expected_months:
        raise AuditError("Canonical graph month axis is not Jan-2022..May-2026.")

    partial_idx = int(
        graph.loc[months == PARTIAL_MASKED_MONTH, "graph_index"].iloc[0]
    )
    false_by_graph = (~v2_mask[:, :, 0]).sum(axis=1)
    expected_false = np.zeros(53, dtype=np.int64)
    expected_false[partial_idx] = 484
    if not np.array_equal(false_by_graph, expected_false):
        raise AuditError(
            "Candidate mask is not exactly May-2026 fully masked and all prior "
            "months observed."
        )

    return (
        nodes,
        graph,
        v1_targets,
        v1_mask,
        v2_nodes,
        v2_graph,
        v2_targets,
        v2_mask,
    )


def load_assigned(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise AuditError(f"Missing assigned request artifact: {path}")

    df = pd.read_csv(
        path,
        dtype={"CTUID": "string", "ID_UNIQUE": "string"},
        low_memory=False,
    )
    required = {"CTUID", "ID_UNIQUE", "ACTI_NOM", "date", "month", "lon", "lat"}
    missing = required - set(df.columns)
    if missing:
        raise AuditError(
            f"Assigned request artifact missing columns: {sorted(missing)}"
        )

    if df["ID_UNIQUE"].isna().any():
        raise AuditError("Assigned request artifact has null ID_UNIQUE values.")
    if df["ID_UNIQUE"].duplicated().any():
        dupes = df.loc[df["ID_UNIQUE"].duplicated(False), "ID_UNIQUE"].head(20)
        raise AuditError(
            "Assigned request artifact has duplicate ID_UNIQUE values: "
            + ", ".join(dupes.astype(str))
        )

    df["date_parsed"] = pd.to_datetime(df["date"], errors="coerce")
    if df["date_parsed"].isna().any():
        raise AuditError("Assigned request artifact has unparsable `date` values.")

    df["month_period"] = df["date_parsed"].dt.to_period("M")
    df["lon"] = pd.to_numeric(df["lon"], errors="coerce")
    df["lat"] = pd.to_numeric(df["lat"], errors="coerce")

    if df[["lon", "lat"]].isna().any().any():
        raise AuditError("Assigned request artifact has invalid lon/lat.")

    unexpected = set(df["ACTI_NOM"].dropna().unique()) - set(H3_CATEGORIES)
    if unexpected:
        raise AuditError(f"Unexpected H3 categories: {sorted(unexpected)}")

    return df


def load_forensic(path: Path) -> pd.DataFrame:
    p = path / "request_level_weather_match.parquet"
    if not p.exists():
        raise AuditError(f"Missing forensic request table: {p}")

    df = pd.read_parquet(p)
    required = {
        "ID_UNIQUE",
        "ACTI_NOM",
        "DDS_DATE_CREATION",
        "month",
        "CTUID",
        "lon",
        "lat",
        "t2m_at_request_C",
        "min_t2m_previous_3h_C",
        "min_t2m_previous_6h_C",
        "retained_v2",
        "retention_reason",
        "weather_required_for_v2",
        "dst_ambiguous_local_time",
        "dst_nonexistent_local_time",
    }
    missing = required - set(df.columns)
    if missing:
        raise AuditError(
            f"Forensic request table missing columns: {sorted(missing)}"
        )

    df["ID_UNIQUE"] = df["ID_UNIQUE"].astype("string")
    df["CTUID"] = df["CTUID"].astype("string")
    if df["ID_UNIQUE"].duplicated().any():
        raise AuditError("Forensic request table has duplicate ID_UNIQUE values.")

    df["date_parsed"] = pd.to_datetime(df["DDS_DATE_CREATION"], errors="coerce")
    if df["date_parsed"].isna().any():
        raise AuditError("Forensic request table has unparsable timestamps.")
    df["month_period"] = df["date_parsed"].dt.to_period("M")

    return df


def verify_forensic_cohort(
    assigned: pd.DataFrame,
    forensic: pd.DataFrame,
) -> dict[str, Any]:
    if len(assigned) != len(forensic):
        raise AuditError(
            f"Assigned/forensic row-count mismatch: {len(assigned)} != "
            f"{len(forensic)}"
        )

    a = assigned.set_index("ID_UNIQUE").sort_index()
    f = forensic.set_index("ID_UNIQUE").sort_index()

    if not a.index.equals(f.index):
        missing_f = a.index.difference(f.index)
        extra_f = f.index.difference(a.index)
        raise AuditError(
            "Forensic request IDs differ from assigned cohort. "
            f"missing={list(missing_f[:10])}, extra={list(extra_f[:10])}"
        )

    checks = {
        "ACTI_NOM": a["ACTI_NOM"].astype(str).eq(f["ACTI_NOM"].astype(str)),
        "CTUID": a["CTUID"].astype(str).eq(f["CTUID"].astype(str)),
        "date": a["date_parsed"].eq(f["date_parsed"]),
        "lon": np.isclose(
            a["lon"].to_numpy(dtype=float),
            pd.to_numeric(f["lon"]).to_numpy(dtype=float),
            atol=1e-12,
            rtol=0.0,
        ),
        "lat": np.isclose(
            a["lat"].to_numpy(dtype=float),
            pd.to_numeric(f["lat"]).to_numpy(dtype=float),
            atol=1e-12,
            rtol=0.0,
        ),
    }

    for field, ok in checks.items():
        if isinstance(ok, pd.Series):
            passed = bool(ok.all())
        else:
            passed = bool(np.asarray(ok).all())
        if not passed:
            raise AuditError(
                f"Forensic request table differs from assigned cohort in {field}."
            )

    return {
        "row_count": int(len(assigned)),
        "unique_id_count": int(assigned["ID_UNIQUE"].nunique()),
        "exact_request_cohort_match": True,
    }


def era5_path(era5_root: Path, month: pd.Period) -> Path:
    return (
        era5_root
        / "arco"
        / f"year={month.year:04d}"
        / f"month={month.month:02d}"
        / f"era5_land_arco_{month.year:04d}_{month.month:02d}.nc"
    )


def open_temperature_month(
    era5_root: Path,
    month: pd.Period,
) -> xr.DataArray:
    path = era5_path(era5_root, month)
    if not path.exists():
        raise AuditError(
            f"Missing required raw ERA5-Land ARCO file for {month}: {path}"
        )
    with xr.open_dataset(path) as ds:
        if "2m_temperature" not in ds:
            raise AuditError(f"{path}: missing `2m_temperature`.")
        da = ds["2m_temperature"]
        if da.attrs.get("units") != "K":
            raise AuditError(
                f"{path}: 2m_temperature units={da.attrs.get('units')!r}, "
                "expected 'K'."
            )
        if "time" not in da.coords:
            raise AuditError(f"{path}: missing `time` coordinate.")
        if not {"latitude", "longitude"}.issubset(set(da.coords)):
            raise AuditError(f"{path}: missing latitude/longitude coordinates.")
        return da.load()


def independently_recompute_exact_t2m(
    forensic: pd.DataFrame,
    era5_root: Path,
) -> tuple[pd.Series, dict[str, Any]]:
    slip = forensic.loc[
        forensic["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
        & (forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH)
    ].copy()

    # Independent timezone reconstruction from the original naive timestamp.
    naive = slip["date_parsed"]
    local_nat = naive.dt.tz_localize(
        TZ_MONTREAL,
        ambiguous="NaT",
        nonexistent="NaT",
    )
    if local_nat.isna().any():
        rows = slip.loc[local_nat.isna(), ["ID_UNIQUE", "DDS_DATE_CREATION"]]
        raise AuditError(
            "Independent timezone audit found ambiguous/nonexistent observed "
            "slippery timestamps, but candidate reported none:\n"
            + rows.head(20).to_string(index=False)
        )

    utc = local_nat.dt.tz_convert("UTC").dt.tz_localize(None)
    slip["audit_timestamp_utc"] = utc
    slip["utc_month"] = utc.dt.to_period("M")

    recomputed = pd.Series(
        np.nan,
        index=slip.index,
        dtype="float64",
        name="audit_t2m_at_request_C",
    )

    months_used: list[str] = []
    support_months_used: set[str] = set()

    for month in sorted(slip["utc_month"].unique()):
        x = slip.loc[slip["utc_month"] == month]
        da = open_temperature_month(era5_root, month)
        months_used.append(str(month))

        last_grid_time = pd.Timestamp(da["time"].values[-1])
        needs_forward = bool((x["audit_timestamp_utc"] > last_grid_time).any())

        if needs_forward:
            nxt = month + 1
            next_da = open_temperature_month(era5_root, nxt)
            da = xr.concat(
                [da, next_da.isel(time=slice(0, 1))],
                dim="time",
            )
            support_months_used.add(str(nxt))

        q_time = xr.DataArray(
            x["audit_timestamp_utc"].to_numpy(dtype="datetime64[ns]"),
            dims="points",
        )
        q_lat = xr.DataArray(
            pd.to_numeric(x["lat"]).to_numpy(dtype=float),
            dims="points",
        )
        q_lon = xr.DataArray(
            pd.to_numeric(x["lon"]).to_numpy(dtype=float),
            dims="points",
        )

        values_k = da.interp(
            time=q_time,
            latitude=q_lat,
            longitude=q_lon,
            method="linear",
        ).to_numpy()
        values_c = np.asarray(values_k, dtype=float).reshape(-1) - 273.15
        recomputed.loc[x.index] = values_c

    if recomputed.isna().any():
        rows = slip.loc[
            recomputed.isna(),
            ["ID_UNIQUE", "DDS_DATE_CREATION", "lat", "lon"],
        ]
        raise AuditError(
            f"Independent ERA5 recomputation produced {len(rows)} NaNs:\n"
            + rows.head(20).to_string(index=False)
        )

    meta = {
        "slippery_requests_recomputed": int(len(slip)),
        "utc_months_used": months_used,
        "forward_support_months_used": sorted(support_months_used),
    }
    return recomputed, meta


def compare_recomputed_temperature(
    forensic: pd.DataFrame,
    recomputed: pd.Series,
    tolerance_c: float,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    x = forensic.loc[recomputed.index].copy()
    x["audit_t2m_at_request_C"] = recomputed
    x["builder_t2m_at_request_C"] = pd.to_numeric(
        x["t2m_at_request_C"], errors="coerce"
    )
    x["abs_temperature_difference_C"] = (
        x["audit_t2m_at_request_C"] - x["builder_t2m_at_request_C"]
    ).abs()

    if x["builder_t2m_at_request_C"].isna().any():
        raise AuditError(
            "Candidate forensic table contains missing observed slippery t2m."
        )

    max_diff = float(x["abs_temperature_difference_C"].max())
    n_over = int((x["abs_temperature_difference_C"] > tolerance_c).sum())
    if n_over:
        bad = x.loc[
            x["abs_temperature_difference_C"] > tolerance_c,
            [
                "ID_UNIQUE",
                "ACTI_NOM",
                "DDS_DATE_CREATION",
                "builder_t2m_at_request_C",
                "audit_t2m_at_request_C",
                "abs_temperature_difference_C",
            ],
        ].sort_values("abs_temperature_difference_C", ascending=False)
        raise AuditError(
            f"{n_over} independently recomputed temperatures differ by more "
            f"than {tolerance_c} C; max={max_diff} C.\n"
            + bad.head(20).to_string(index=False)
        )

    comparison = x[
        [
            "ID_UNIQUE",
            "ACTI_NOM",
            "DDS_DATE_CREATION",
            "CTUID",
            "builder_t2m_at_request_C",
            "audit_t2m_at_request_C",
            "abs_temperature_difference_C",
        ]
    ].copy()

    return comparison, {
        "temperature_tolerance_C": float(tolerance_c),
        "max_abs_difference_C": max_diff,
        "mean_abs_difference_C": float(
            comparison["abs_temperature_difference_C"].mean()
        ),
        "rows_over_tolerance": n_over,
        "exact_temperature_recomputation_pass": True,
    }


def independently_derive_retention(
    forensic: pd.DataFrame,
    recomputed: pd.Series,
) -> pd.Series:
    expected = pd.Series(
        False,
        index=forensic.index,
        dtype=bool,
        name="audit_retained_v2",
    )

    observed = forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH
    snow = observed & forensic["ACTI_NOM"].eq(SNOW_REMOVAL_CATEGORY)
    slippery_idx = recomputed.index

    expected.loc[snow] = True
    expected.loc[slippery_idx] = recomputed < FREEZING_THRESHOLD_C

    builder = forensic["retained_v2"].astype(bool)
    if not np.array_equal(
        expected.loc[observed].to_numpy(),
        builder.loc[observed].to_numpy(),
    ):
        bad_idx = forensic.index[
            observed & (expected != builder)
        ]
        bad = forensic.loc[
            bad_idx,
            [
                "ID_UNIQUE",
                "ACTI_NOM",
                "DDS_DATE_CREATION",
                "t2m_at_request_C",
                "retained_v2",
                "retention_reason",
            ],
        ].copy()
        bad["audit_retained_v2"] = expected.loc[bad_idx].to_numpy()
        raise AuditError(
            "Builder retention decisions differ from independent audit:\n"
            + bad.head(30).to_string(index=False)
        )

    return expected


def reconstruct_panel(
    forensic: pd.DataFrame,
    expected_retained: pd.Series,
    nodes: pd.DataFrame,
    graph: pd.DataFrame,
) -> np.ndarray:
    node_lookup = {
        str(row.CTUID): int(row.internal_node_index)
        for row in nodes.itertuples(index=False)
    }
    graph_lookup = {
        normalize_month(row.target_period_month): int(row.graph_index)
        for row in graph.itertuples(index=False)
    }

    x = forensic.loc[
        expected_retained
        & (forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH)
    ].copy()

    grouped = (
        x.groupby(["month_period", "CTUID"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )

    panel = np.zeros((53, 484, 1), dtype=np.float32)

    for row in grouped.itertuples(index=False):
        month = normalize_month(row.month_period)
        ctuid = str(row.CTUID)
        if month not in graph_lookup:
            raise AuditError(f"Retained month missing from graph axis: {month}")
        if ctuid not in node_lookup:
            raise AuditError(f"Retained CTUID missing from node axis: {ctuid}")
        panel[graph_lookup[month], node_lookup[ctuid], 0] = float(row.count)

    # Canonical partial month is masked.
    partial_graph = graph_lookup[PARTIAL_MASKED_MONTH]
    panel[partial_graph, :, 0] = np.nan
    return panel


def compare_candidate_tensor(
    audit_panel: np.ndarray,
    candidate_targets: np.ndarray,
    candidate_mask: np.ndarray,
) -> dict[str, Any]:
    observed = candidate_mask
    if not np.array_equal(
        audit_panel[observed],
        candidate_targets[observed],
    ):
        coords = np.argwhere(
            observed & (audit_panel != candidate_targets)
        )
        preview = [
            {
                "graph_index": int(g),
                "internal_node_index": int(n),
                "channel": int(c),
                "audit_value": float(audit_panel[g, n, c]),
                "candidate_value": float(candidate_targets[g, n, c]),
            }
            for g, n, c in coords[:30]
        ]
        raise AuditError(
            "Candidate tensor differs from independently reconstructed tensor. "
            f"First differences: {preview}"
        )

    if not np.isnan(audit_panel[~observed]).all():
        raise AuditError("Independent audit panel does not preserve masked NaNs.")

    return {
        "exact_observed_cell_match": True,
        "observed_target_sum": int(candidate_targets[observed].sum()),
        "observed_nonzero_cells": int(
            (candidate_targets[observed] > 0).sum()
        ),
    }


def build_threshold_sensitivity(forensic: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    slip = forensic.loc[
        forensic["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
        & (forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH)
    ].copy()

    rows: list[dict[str, Any]] = []
    groups = [("ALL", slip)] + [
        (str(cat), x)
        for cat, x in slip.groupby("ACTI_NOM", observed=True)
    ]

    for cat, x in groups:
        exact = int((x["t2m_at_request_C"] < 0).sum())
        h3 = int((x["min_t2m_previous_3h_C"] < 0).sum())
        h6 = int((x["min_t2m_previous_6h_C"] < 0).sum())
        exact_reject = int(len(x) - exact)
        exact_reject_3h_freeze = int(
            (
                (x["t2m_at_request_C"] >= 0)
                & (x["min_t2m_previous_3h_C"] < 0)
            ).sum()
        )
        exact_reject_6h_freeze = int(
            (
                (x["t2m_at_request_C"] >= 0)
                & (x["min_t2m_previous_6h_C"] < 0)
            ).sum()
        )
        rows.append(
            {
                "ACTI_NOM": cat,
                "slippery_requests": int(len(x)),
                "exact_t2m_lt_0": exact,
                "previous_3h_min_lt_0": h3,
                "previous_6h_min_lt_0": h6,
                "exact_rejected": exact_reject,
                "exact_rejected_but_3h_freezing": exact_reject_3h_freeze,
                "exact_rejected_but_6h_freezing": exact_reject_6h_freeze,
                "share_exact_rejected_with_3h_freezing": (
                    exact_reject_3h_freeze / exact_reject
                    if exact_reject
                    else math.nan
                ),
                "share_exact_rejected_with_6h_freezing": (
                    exact_reject_6h_freeze / exact_reject
                    if exact_reject
                    else math.nan
                ),
            }
        )

    out = pd.DataFrame(rows)

    all_row = out.loc[out["ACTI_NOM"] == "ALL"].iloc[0]
    if not (
        int(all_row["exact_t2m_lt_0"])
        <= int(all_row["previous_3h_min_lt_0"])
        <= int(all_row["previous_6h_min_lt_0"])
    ):
        raise AuditError(
            "Threshold sensitivity is non-monotonic: exact <= 3h <= 6h failed."
        )

    summary = {
        "slippery_requests": int(all_row["slippery_requests"]),
        "exact_retained": int(all_row["exact_t2m_lt_0"]),
        "exact_rejected": int(all_row["exact_rejected"]),
        "exact_rejected_but_previous_3h_freezing": int(
            all_row["exact_rejected_but_3h_freezing"]
        ),
        "exact_rejected_but_previous_6h_freezing": int(
            all_row["exact_rejected_but_6h_freezing"]
        ),
        "share_exact_rejected_with_previous_3h_freezing": float(
            all_row["share_exact_rejected_with_3h_freezing"]
        ),
        "share_exact_rejected_with_previous_6h_freezing": float(
            all_row["share_exact_rejected_with_6h_freezing"]
        ),
        "interpretation": (
            "Sensitivity is diagnostic only. It quantifies how many calls "
            "would be retained under a recent-freezing-window ontology, but "
            "does not alter the primary exact-request-time rule."
        ),
    }
    return out, summary


def build_category_comparison(
    forensic: pd.DataFrame,
    expected_retained: pd.Series,
) -> pd.DataFrame:
    rows = []
    observed = forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH
    for cat in H3_CATEGORIES:
        x = forensic.loc[observed & forensic["ACTI_NOM"].eq(cat)]
        retained = expected_retained.loc[x.index]
        rows.append(
            {
                "ACTI_NOM": cat,
                "v1_request_count": int(len(x)),
                "v2_retained_count": int(retained.sum()),
                "removed_count": int(len(x) - retained.sum()),
                "retention_rate": (
                    float(retained.mean()) if len(x) else math.nan
                ),
                "temperature_min_C": (
                    float(x["t2m_at_request_C"].min())
                    if cat in SLIPPERY_CATEGORIES
                    else math.nan
                ),
                "temperature_median_C": (
                    float(x["t2m_at_request_C"].median())
                    if cat in SLIPPERY_CATEGORIES
                    else math.nan
                ),
                "temperature_max_C": (
                    float(x["t2m_at_request_C"].max())
                    if cat in SLIPPERY_CATEGORIES
                    else math.nan
                ),
            }
        )
    return pd.DataFrame(rows)


def build_monthly_comparison(
    forensic: pd.DataFrame,
    expected_retained: pd.Series,
) -> pd.DataFrame:
    x = forensic.copy()
    x["audit_retained_v2"] = expected_retained
    x["calendar_month"] = x["month_period"].astype(str)

    out = (
        x.groupby("calendar_month", observed=True)
        .agg(
            v1_request_count=("ID_UNIQUE", "size"),
            v2_retained_count=("audit_retained_v2", "sum"),
        )
        .reset_index()
    )
    out["removed_count"] = out["v1_request_count"] - out["v2_retained_count"]
    out["retention_rate"] = (
        out["v2_retained_count"] / out["v1_request_count"]
    )
    out["target_month_observed"] = (
        pd.PeriodIndex(out["calendar_month"], freq="M")
        <= LAST_FULLY_OBSERVED_MONTH
    )
    return out


def build_near_threshold(forensic: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    slip = forensic.loc[
        forensic["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
        & (forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH)
    ].copy()
    slip["abs_t2m_C"] = slip["t2m_at_request_C"].abs()
    near = slip.loc[slip["abs_t2m_C"] <= 0.25].copy()
    near = near.sort_values(
        ["abs_t2m_C", "DDS_DATE_CREATION", "ID_UNIQUE"]
    )
    cols = [
        "ID_UNIQUE",
        "ACTI_NOM",
        "DDS_DATE_CREATION",
        "CTUID",
        "lon",
        "lat",
        "t2m_at_request_C",
        "min_t2m_previous_3h_C",
        "min_t2m_previous_6h_C",
        "retained_v2",
        "abs_t2m_C",
    ]
    summary = {
        "within_0_01C": int((slip["abs_t2m_C"] <= 0.01).sum()),
        "within_0_05C": int((slip["abs_t2m_C"] <= 0.05).sum()),
        "within_0_10C": int((slip["abs_t2m_C"] <= 0.10).sum()),
        "within_0_25C": int((slip["abs_t2m_C"] <= 0.25).sum()),
    }
    return near[cols], summary


def build_offseason_summary(forensic: pd.DataFrame) -> dict[str, Any]:
    observed = forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH
    month_num = forensic["date_parsed"].dt.month
    offseason = observed & month_num.isin([6, 7, 8, 9, 10])
    x = forensic.loc[offseason]
    return {
        "jun_oct_request_count": int(len(x)),
        "jun_oct_retained_count": int(x["retained_v2"].sum()),
        "jun_oct_by_category": {
            str(k): int(v)
            for k, v in x.groupby("ACTI_NOM", observed=True).size().to_dict().items()
        },
        "note": (
            "No seasonal filter is applied. These rows are retained/rejected "
            "only by the target ontology and are reported as diagnostics."
        ),
    }


def write_report(
    path: Path,
    summary: dict[str, Any],
) -> None:
    s = summary
    lines = [
        "# H3 weather-conditioned 311 candidate v2 — independent audit",
        "",
        f"- Audit script version: `{SCRIPT_VERSION}`",
        f"- Overall status: **{s['status']}**",
        "",
        "## Core reconstruction",
        "",
        f"- Frozen H3 v1 observed target sum: "
        f"{s['v1']['observed_target_sum']:,}",
        f"- H3 v2 observed target sum: "
        f"{s['candidate']['observed_target_sum']:,}",
        f"- Removed from v1: {s['candidate']['removed_from_v1']:,}",
        f"- Independent target-tensor reconstruction exact match: "
        f"{s['candidate']['exact_observed_cell_match']}",
        "",
        "## Weather verification",
        "",
        f"- Observed slippery requests independently recomputed from raw ARCO: "
        f"{s['era5']['slippery_requests_recomputed']:,}",
        f"- Missing exact t2m: {s['era5']['missing_exact_t2m']:,}",
        f"- Maximum builder-vs-audit exact-t2m difference: "
        f"{s['era5']['max_abs_difference_C']:.12g} °C",
        f"- DST ambiguous observed slippery requests: "
        f"{s['timezone']['dst_ambiguous_observed_slippery']:,}",
        f"- DST nonexistent observed slippery requests: "
        f"{s['timezone']['dst_nonexistent_observed_slippery']:,}",
        "",
        "## Primary ontology",
        "",
        "- `Opération déneigement`: retained directly.",
        "- `Trottoir glissant` / `Chaussée glissante`: retained iff exact "
        "request-time ERA5-Land 2 m temperature is `< 0 °C`.",
        "- May 2026 remains fully masked.",
        "",
        "## Sensitivity",
        "",
        f"- Exact-time `<0 °C`: "
        f"{s['sensitivity']['exact_retained']:,} slippery requests.",
        f"- Exact-rule rejected calls with freezing in prior 3h: "
        f"{s['sensitivity']['exact_rejected_but_previous_3h_freezing']:,} "
        f"({100*s['sensitivity']['share_exact_rejected_with_previous_3h_freezing']:.2f}% "
        "of exact-rule rejections).",
        f"- Exact-rule rejected calls with freezing in prior 6h: "
        f"{s['sensitivity']['exact_rejected_but_previous_6h_freezing']:,} "
        f"({100*s['sensitivity']['share_exact_rejected_with_previous_6h_freezing']:.2f}% "
        "of exact-rule rejections).",
        "",
        "These 3h/6h figures are **sensitivity diagnostics only**. They show "
        "that a recent-freezing-window ontology would materially differ from "
        "the exact-request-time ontology; the audit does not silently substitute "
        "one definition for the other.",
        "",
        "## Freeze recommendation",
        "",
        s["freeze_recommendation"],
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    root = detect_root(args.root)

    v1_dir = root / V1_TARGET_REL
    candidate_dir = root / V2_CANDIDATE_REL
    assigned_path = root / ASSIGNED_REL
    forensic_dir = root / FORENSIC_REL
    era5_root = root / ERA5_RAW_REL
    audit_out = resolve_under_root(root, args.output, AUDIT_OUT_REL)

    print("=" * 76)
    print("H3 WEATHER-CONDITIONED 311 CANDIDATE v2 — INDEPENDENT AUDIT")
    print("=" * 76)
    print(f"root:       {root}")
    print(f"H3 v1:     {v1_dir}")
    print(f"candidate: {candidate_dir}")
    print(f"forensic:  {forensic_dir}")
    print(f"audit out: {audit_out}")

    tmp_out: Path | None = None

    try:
        print("\n[1/9] Verifying frozen H3 v1 SHA256 manifest...")
        v1_hashes_before = verify_sha256_manifest(v1_dir)
        print(f"[PASS] verified {len(v1_hashes_before)} frozen H3 v1 files")

        print("\n[2/9] Validating candidate tensor/axes/mask contract...")
        (
            nodes,
            graph,
            v1_targets,
            v1_mask,
            _,
            _,
            v2_targets,
            v2_mask,
        ) = load_axes_and_arrays(v1_dir, candidate_dir)
        print("[PASS] candidate axes equal H3 v1 and mask is unchanged")

        print("\n[3/9] Verifying forensic request cohort against frozen-v1 assignment...")
        assigned = load_assigned(assigned_path)
        forensic = load_forensic(forensic_dir)
        cohort = verify_forensic_cohort(assigned, forensic)
        print(
            f"[PASS] exact {cohort['row_count']:,}-request cohort match"
        )

        observed = forensic["month_period"] <= LAST_FULLY_OBSERVED_MONTH
        slippery_observed = (
            observed & forensic["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
        )
        dst_amb = int(
            (
                slippery_observed
                & forensic["dst_ambiguous_local_time"].astype(bool)
            ).sum()
        )
        dst_non = int(
            (
                slippery_observed
                & forensic["dst_nonexistent_local_time"].astype(bool)
            ).sum()
        )
        if dst_amb or dst_non:
            raise AuditError(
                "Candidate reports DST-ambiguous/nonexistent observed slippery "
                f"requests: ambiguous={dst_amb}, nonexistent={dst_non}"
            )
        print("[PASS] no observed slippery request hits a DST ambiguity/gap")

        print("\n[4/9] Independently recomputing exact request-time ERA5 t2m...")
        recomputed, era5_meta = independently_recompute_exact_t2m(
            forensic,
            era5_root,
        )
        comparison, temp_check = compare_recomputed_temperature(
            forensic,
            recomputed,
            args.temperature_tolerance_c,
        )
        print(
            f"[PASS] {len(recomputed):,} slippery temperatures independently "
            f"recomputed; max |Δ|={temp_check['max_abs_difference_C']:.3g} C"
        )

        print("\n[5/9] Independently re-deriving retention decisions...")
        expected_retained = independently_derive_retention(
            forensic,
            recomputed,
        )
        exact_retained = int(
            expected_retained.loc[slippery_observed].sum()
        )
        print(
            f"[PASS] candidate retention decisions exactly match audit; "
            f"slippery retained={exact_retained:,}"
        )

        print("\n[6/9] Independently reconstructing 53 x 484 target tensor...")
        audit_panel = reconstruct_panel(
            forensic,
            expected_retained,
            nodes,
            graph,
        )
        tensor_check = compare_candidate_tensor(
            audit_panel,
            v2_targets,
            v2_mask,
        )
        print(
            f"[PASS] exact candidate tensor match; observed sum="
            f"{tensor_check['observed_target_sum']:,}"
        )

        print("\n[7/9] Computing scientific sensitivity diagnostics...")
        sensitivity_table, sensitivity = build_threshold_sensitivity(forensic)
        category_table = build_category_comparison(
            forensic,
            expected_retained,
        )
        monthly_table = build_monthly_comparison(
            forensic,
            expected_retained,
        )
        near_table, near_summary = build_near_threshold(forensic)
        offseason = build_offseason_summary(forensic)

        print(
            "[INFO] exact-rule rejected but prior-3h freezing: "
            f"{sensitivity['exact_rejected_but_previous_3h_freezing']:,} "
            f"({100*sensitivity['share_exact_rejected_with_previous_3h_freezing']:.2f}% "
            "of exact-rule rejections)"
        )
        print(
            "[INFO] exact-rule rejected but prior-6h freezing: "
            f"{sensitivity['exact_rejected_but_previous_6h_freezing']:,} "
            f"({100*sensitivity['share_exact_rejected_with_previous_6h_freezing']:.2f}% "
            "of exact-rule rejections)"
        )
        print(
            f"[INFO] near threshold |T|<=0.25 C: "
            f"{near_summary['within_0_25C']:,}"
        )

        print("\n[8/9] Writing standalone audit artifacts...")
        tmp_out = safe_make_temp_dir(audit_out)

        comparison.to_parquet(
            tmp_out / "era5_exact_t2m_recompute_comparison.parquet",
            index=False,
        )
        sensitivity_table.to_csv(
            tmp_out / "threshold_sensitivity.csv",
            index=False,
        )
        category_table.to_csv(
            tmp_out / "v1_v2_category_comparison.csv",
            index=False,
        )
        monthly_table.to_csv(
            tmp_out / "v1_v2_monthly_comparison.csv",
            index=False,
        )
        near_table.to_csv(
            tmp_out / "near_threshold_cases.csv",
            index=False,
        )

        v1_sum = int(v1_targets[v1_mask].sum())
        v2_sum = int(v2_targets[v2_mask].sum())

        # The exact-time ontology is internally consistent and reproducible.
        # The sensitivity is material enough that it must remain explicit in
        # the frozen documentation rather than being hidden.
        freeze_recommendation = (
            "PASS for freezing as the explicitly defined **exact-request-time "
            "< 0 °C ontology**. The prior-3h/prior-6h sensitivity is material "
            "and must be preserved in the release documentation; freezing this "
            "candidate must not be described as equivalent to a general "
            "'recent freezing conditions' target."
        )

        summary = {
            "status": "PASS",
            "audit_script": {
                "version": SCRIPT_VERSION,
                "path": relpath(Path(__file__), root),
                "sha256": sha256_file(Path(__file__).resolve()),
            },
            "v1": {
                "observed_target_sum": v1_sum,
                "sha256_manifest_verified_before_and_after": True,
            },
            "candidate": {
                **tensor_check,
                "removed_from_v1": v1_sum - v2_sum,
                "shape": list(v2_targets.shape),
                "mask_exactly_equals_v1": True,
                "may_2026_fully_masked": True,
            },
            "request_cohort": cohort,
            "timezone": {
                "interpretation": "America/Toronto civil time -> UTC",
                "dst_ambiguous_observed_slippery": dst_amb,
                "dst_nonexistent_observed_slippery": dst_non,
            },
            "era5": {
                **era5_meta,
                **temp_check,
                "missing_exact_t2m": int(recomputed.isna().sum()),
                "source": "raw ERA5-Land ARCO hourly 2m_temperature",
            },
            "retention": {
                "snow_removal_observed": int(
                    (
                        observed
                        & forensic["ACTI_NOM"].eq(SNOW_REMOVAL_CATEGORY)
                    ).sum()
                ),
                "snow_removal_retained": int(
                    (
                        observed
                        & forensic["ACTI_NOM"].eq(SNOW_REMOVAL_CATEGORY)
                        & expected_retained
                    ).sum()
                ),
                "slippery_observed": int(slippery_observed.sum()),
                "slippery_retained_exact_lt_0C": exact_retained,
                "slippery_rejected_exact_ge_0C": int(
                    slippery_observed.sum() - exact_retained
                ),
            },
            "sensitivity": sensitivity,
            "near_threshold": near_summary,
            "offseason": offseason,
            "freeze_recommendation": freeze_recommendation,
        }

        json_dump(tmp_out / "audit_summary.json", summary)
        write_report(tmp_out / "audit_report.md", summary)

        fingerprints = {}
        for p in sorted(tmp_out.rglob("*")):
            if p.is_file():
                fingerprints[str(p.relative_to(tmp_out))] = sha256_file(p)
        json_dump(
            tmp_out / "derived_output_sha256.json",
            fingerprints,
        )
        print("[PASS] staged audit artifacts written")

        print("\n[9/9] Re-verifying H3 v1 immutability and publishing audit...")
        v1_hashes_after = verify_sha256_manifest(v1_dir)
        if v1_hashes_before != v1_hashes_after:
            raise AuditError("Frozen H3 v1 changed during audit.")
        print("[PASS] frozen H3 v1 remains byte-identical")

        atomic_publish(tmp_out, audit_out)
        tmp_out = None

        print("\n" + "=" * 76)
        print("PASS — H3 v2 INDEPENDENT AUDIT COMPLETE")
        print("=" * 76)
        print(f"Audit outputs:\n  {audit_out}")
        print()
        print(f"H3 v1 observed total: {v1_sum:,}")
        print(f"H3 v2 observed total: {v2_sum:,}")
        print(f"Removed by exact <0 C slippery rule: {v1_sum - v2_sum:,}")
        print(
            "Rejected exact-rule calls with prior-3h freezing: "
            f"{sensitivity['exact_rejected_but_previous_3h_freezing']:,}"
        )
        print(
            "Rejected exact-rule calls with prior-6h freezing: "
            f"{sensitivity['exact_rejected_but_previous_6h_freezing']:,}"
        )
        print()
        print("Freeze recommendation:")
        print(f"  {freeze_recommendation}")
        print()
        print(
            "Next gate after reviewing this audit: "
            "08_freeze_h3_weather_conditioned_target_v2.py"
        )
        return 0

    except Exception as exc:
        print("\n" + "=" * 76, file=sys.stderr)
        print("AUDIT FAILED — NO EXISTING ARTIFACT WAS MODIFIED", file=sys.stderr)
        print("=" * 76, file=sys.stderr)
        print(str(exc), file=sys.stderr)
        if tmp_out is not None and tmp_out.exists():
            shutil.rmtree(tmp_out, ignore_errors=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
