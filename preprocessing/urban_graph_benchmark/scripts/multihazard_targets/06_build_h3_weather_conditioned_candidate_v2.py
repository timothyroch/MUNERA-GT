#!/usr/bin/env python3
"""
Build the H3 weather-conditioned Montréal 311 candidate target (v2).

Scientific purpose
------------------
H3 v1 is the frozen monthly Montréal 311 burden target containing:
  - Opération déneigement
  - Trottoir glissant
  - Chaussée glissante

H3 v2 preserves the v1 request cohort, spatial assignment, canonical axes,
monthly aggregation, and partial-month masking, but changes the semantic rule
for slippery-surface requests:

  Opération déneigement
      -> retained directly

  Trottoir glissant / Chaussée glissante
      -> retained iff matched ERA5-Land 2 m temperature is < 0 °C

DDS_DATE_CREATION is interpreted as Montréal civil time
(America/Toronto) and converted to UTC before matching ERA5-Land.

Important invariants
--------------------
- H3 v1 is READ-ONLY and verified from its SHA256SUMS manifest.
- The existing H3 v1 assigned-request spatial mapping is reused. Its frozen
  timestamp field is `date` (parsed from raw `DDS_DATE_CREATION`) and is
  normalized in memory without changing the artifact.
- The assigned-request table is independently checked to reconstruct the
  frozen v1 target exactly.
  Therefore v2 changes the weather-conditioning semantics, not the spatial
  assignment semantics.
- The existing v1 observation mask is reused byte-for-byte logically:
  May 2026 remains the only fully masked target month.
- No existing artifact is overwritten.
- Outputs are staged in temporary directories and atomically renamed only
  after all build-time checks pass.

Primary weather match
---------------------
ERA5-Land ARCO `2m_temperature` is linearly interpolated:
  - in time, to the exact request timestamp in UTC;
  - in latitude/longitude, to the request location.

The canonical ARCO archive layout is:
  data/external/era5_land/raw/arco/year=YYYY/month=MM/
      era5_land_arco_YYYY_MM.nc

Exact-time linear interpolation may cross a UTC month boundary. Example:
a Montréal request at 18:41 EST on February 28 is 23:41 UTC, which requires
both 23:00 UTC from February and 00:00 UTC from March. The builder therefore
loads the one-hour forward support month when needed and augments each monthly
temperature array with the next month's first hourly slice before interpolation.

The frozen H3 target masks May 2026 completely. Therefore no May-2026
temperature is required to construct the candidate target; weather matching
is performed only for fully observed target months through April 2026.

Diagnostics also compute the minimum interpolated t2m over request time and
the preceding 3 h / 6 h at one-hour offsets. These diagnostics DO NOT change
the primary v2 target rule.

DST policy
----------
For ordinary timestamps, America/Toronto -> UTC is unique.

For fall-back ambiguous timestamps, both DST and standard-time interpretations
are evaluated:
  - retain slippery request only if BOTH interpretations are < 0 °C;
  - reject if both are >= 0 °C;
  - conservatively reject if the two interpretations disagree or cannot both
    be evaluated.

For spring-forward nonexistent timestamps, slippery requests are
conservatively rejected and explicitly audited.

This policy prevents a silent arbitrary UTC choice from determining the label.

Expected repository location
----------------------------
urban_graph_benchmark/scripts/multihazard_targets/
    06_build_h3_weather_conditioned_candidate_v2.py

Typical invocation
------------------
python urban_graph_benchmark/scripts/multihazard_targets/\
06_build_h3_weather_conditioned_candidate_v2.py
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
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr


SCRIPT_VERSION = "2.0.4"

TZ_MONTREAL = "America/Toronto"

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

FREEZING_THRESHOLD_C = 0.0

FIRST_TARGET_MONTH = pd.Period("2022-01", freq="M")
LAST_TARGET_MONTH = pd.Period("2026-05", freq="M")
LAST_FULLY_OBSERVED_MONTH = pd.Period("2026-04", freq="M")
PARTIAL_MASKED_MONTH = pd.Period("2026-05", freq="M")

EXPECTED_SHAPE = (53, 484, 1)

BASE_REL = Path("data/ville_ai_unified_484_v0_ugnnv2")
V1_TARGET_REL = BASE_REL / "multihazard_targets/H3_winter_311_v1"
V1_ASSIGNED_REL = Path(
    "transformation/winter311_484_audit/winter311_assigned_requests.csv"
)
RAW_311_REL = Path("transformation/requetes311.csv")

ERA5_RAW_REL = Path("data/external/era5_land/raw")

FORENSIC_OUT_REL = Path(
    "transformation/winter311_484_audit/h3_weather_conditioned_v2"
)
CANDIDATE_OUT_REL = (
    BASE_REL
    / "multihazard_targets/H3_weather_conditioned_311_candidate_v2"
)

REQUIRED_ASSIGNED_COLUMNS = {
    "ACTI_NOM",
    "CTUID",
}

REQUEST_LEVEL_COLUMNS_PREFERRED = [
    "ID_UNIQUE",
    "ACTI_NOM",
    "DDS_DATE_CREATION",
    "date",
    "CTUID",
    "lon",
    "lat",
    "LOC_LONG",
    "LOC_LAT",
]


class BuildError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build H3 weather-conditioned 311 candidate v2."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root. Auto-detected when omitted.",
    )
    parser.add_argument(
        "--assigned-requests",
        type=Path,
        default=None,
        help=(
            "Override the frozen-v1 spatially assigned H3 request table. "
            f"Default: {V1_ASSIGNED_REL}"
        ),
    )
    parser.add_argument(
        "--era5-root",
        type=Path,
        default=None,
        help=f"Override ERA5-Land raw root. Default: {ERA5_RAW_REL}",
    )
    parser.add_argument(
        "--forensic-output",
        type=Path,
        default=None,
        help=f"Override forensic output dir. Default: {FORENSIC_OUT_REL}",
    )
    parser.add_argument(
        "--candidate-output",
        type=Path,
        default=None,
        help=f"Override candidate output dir. Default: {CANDIDATE_OUT_REL}",
    )
    parser.add_argument(
        "--skip-raw-311-hash-check",
        action="store_true",
        help=(
            "Skip hashing the 753 MB raw 311 file against frozen v1 provenance. "
            "Not recommended for the canonical build."
        ),
    )
    return parser.parse_args()


def detect_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / "urban_graph_benchmark").exists():
            raise BuildError(f"Invalid --root: {root}")
        return root

    here = Path(__file__).resolve()
    candidates = [here.parents[3], Path.cwd().resolve()]
    for candidate in candidates:
        if (
            (candidate / "urban_graph_benchmark").exists()
            and (candidate / BASE_REL).exists()
        ):
            return candidate
    raise BuildError(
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


def file_record(path: Path, root: Path, with_sha: bool = True) -> dict[str, Any]:
    stat = path.stat()
    out = {
        "path": relpath(path, root),
        "size_bytes": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }
    if with_sha:
        out["sha256"] = sha256_file(path)
    return out


def json_dump(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )


def normalize_month(value: Any) -> pd.Period:
    if isinstance(value, pd.Period):
        return value.asfreq("M")
    if pd.isna(value):
        raise BuildError("Encountered null month in canonical graph index.")
    return pd.Period(str(value)[:7], freq="M")


def verify_sha256_manifest(directory: Path) -> dict[str, str]:
    manifest = directory / "SHA256SUMS"
    if not manifest.exists():
        raise BuildError(f"Missing frozen SHA256SUMS: {manifest}")

    verified: dict[str, str] = {}
    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            expected, rel = line.split(maxsplit=1)
        except ValueError as exc:
            raise BuildError(f"Malformed SHA256SUMS line: {raw_line!r}") from exc
        rel = rel.lstrip("* ").strip()
        p = directory / rel
        if not p.exists():
            raise BuildError(f"Frozen manifest references missing file: {p}")
        actual = sha256_file(p)
        if actual != expected:
            raise BuildError(
                f"Frozen artifact hash mismatch:\n"
                f"  {p}\n"
                f"  expected={expected}\n"
                f"  actual  ={actual}"
            )
        verified[rel] = actual
    return verified


def dataframe_sha256_parquet(path: Path) -> str:
    return sha256_file(path)


def safe_make_temp_dir(final_dir: Path) -> Path:
    final_dir.parent.mkdir(parents=True, exist_ok=True)
    if final_dir.exists():
        raise BuildError(
            f"Refusing to overwrite existing output directory:\n  {final_dir}"
        )
    return Path(
        tempfile.mkdtemp(
            prefix=f".{final_dir.name}.tmp.",
            dir=str(final_dir.parent),
        )
    )


def atomic_publish(tmp_dir: Path, final_dir: Path) -> None:
    if final_dir.exists():
        raise BuildError(f"Output appeared during build: {final_dir}")
    os.replace(tmp_dir, final_dir)


def load_v1_axes_and_target(v1_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    required = [
        v1_dir / "node_index.parquet",
        v1_dir / "graph_sample_index.parquet",
        v1_dir / "targets.npy",
        v1_dir / "target_mask.npy",
        v1_dir / "source_provenance.json",
    ]
    for p in required:
        if not p.exists():
            raise BuildError(f"Missing frozen H3 v1 artifact: {p}")

    node_index = pd.read_parquet(v1_dir / "node_index.parquet")
    graph_index = pd.read_parquet(v1_dir / "graph_sample_index.parquet")
    targets = np.load(v1_dir / "targets.npy", allow_pickle=False)
    mask = np.load(v1_dir / "target_mask.npy", allow_pickle=False)

    if targets.shape != EXPECTED_SHAPE:
        raise BuildError(
            f"H3 v1 target shape mismatch: {targets.shape} != {EXPECTED_SHAPE}"
        )
    if mask.shape != EXPECTED_SHAPE:
        raise BuildError(
            f"H3 v1 mask shape mismatch: {mask.shape} != {EXPECTED_SHAPE}"
        )
    if targets.dtype != np.float32:
        raise BuildError(f"H3 v1 target dtype is {targets.dtype}, expected float32")
    if mask.dtype != np.bool_:
        raise BuildError(f"H3 v1 mask dtype is {mask.dtype}, expected bool")

    required_node = {"internal_node_index", "CTUID"}
    if not required_node.issubset(node_index.columns):
        raise BuildError(
            f"node_index missing columns: {sorted(required_node - set(node_index.columns))}"
        )
    required_graph = {"graph_index", "target_period_month"}
    if not required_graph.issubset(graph_index.columns):
        raise BuildError(
            "graph_sample_index missing graph_index/target_period_month"
        )

    node_index = node_index.sort_values("internal_node_index").reset_index(drop=True)
    graph_index = graph_index.sort_values("graph_index").reset_index(drop=True)

    if node_index["internal_node_index"].tolist() != list(range(EXPECTED_SHAPE[1])):
        raise BuildError("Canonical internal_node_index is not exactly 0..483.")
    if graph_index["graph_index"].tolist() != list(range(EXPECTED_SHAPE[0])):
        raise BuildError("Canonical graph_index is not exactly 0..52.")

    months = graph_index["target_period_month"].map(normalize_month)
    expected = list(
        pd.period_range(FIRST_TARGET_MONTH, LAST_TARGET_MONTH, freq="M")
    )
    if list(months) != expected:
        raise BuildError("Canonical graph month axis is not Jan-2022..May-2026.")

    partial_idx = int(
        graph_index.loc[
            months == PARTIAL_MASKED_MONTH, "graph_index"
        ].iloc[0]
    )
    false_by_graph = (~mask[:, :, 0]).sum(axis=1)
    expected_false = np.zeros(EXPECTED_SHAPE[0], dtype=np.int64)
    expected_false[partial_idx] = EXPECTED_SHAPE[1]
    if not np.array_equal(false_by_graph, expected_false):
        raise BuildError(
            "H3 v1 mask no longer has May-2026 as the sole fully masked month."
        )

    return node_index, graph_index, targets, mask


def choose_lon_lat_columns(columns: set[str]) -> tuple[str, str]:
    if {"lon", "lat"}.issubset(columns):
        return "lon", "lat"
    if {"LOC_LONG", "LOC_LAT"}.issubset(columns):
        return "LOC_LONG", "LOC_LAT"
    raise BuildError(
        "Assigned H3 request table has neither lon/lat nor LOC_LONG/LOC_LAT."
    )


def load_assigned_requests(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise BuildError(f"Missing assigned H3 request table: {path}")

    header = pd.read_csv(path, nrows=0)
    cols = set(header.columns)
    missing = REQUIRED_ASSIGNED_COLUMNS - cols
    if missing:
        raise BuildError(
            f"Assigned H3 request table missing required columns: {sorted(missing)}"
        )

    if "DDS_DATE_CREATION" in cols:
        timestamp_col = "DDS_DATE_CREATION"
    elif "date" in cols:
        timestamp_col = "date"
    else:
        raise BuildError(
            "Assigned H3 request table has neither DDS_DATE_CREATION nor date."
        )

    lon_col, lat_col = choose_lon_lat_columns(cols)

    usecols = [
        c
        for c in REQUEST_LEVEL_COLUMNS_PREFERRED
        if c in cols
    ]
    for c in REQUIRED_ASSIGNED_COLUMNS:
        if c not in usecols:
            usecols.append(c)
    if timestamp_col not in usecols:
        usecols.append(timestamp_col)

    dtype: dict[str, Any] = {"CTUID": "string"}
    if "ID_UNIQUE" in usecols:
        dtype["ID_UNIQUE"] = "string"

    df = pd.read_csv(
        path,
        usecols=usecols,
        dtype=dtype,
        low_memory=False,
    )

    if lon_col != "lon":
        df["lon"] = pd.to_numeric(df[lon_col], errors="coerce")
    else:
        df["lon"] = pd.to_numeric(df["lon"], errors="coerce")

    if lat_col != "lat":
        df["lat"] = pd.to_numeric(df[lat_col], errors="coerce")
    else:
        df["lat"] = pd.to_numeric(df["lat"], errors="coerce")

    df["CTUID"] = df["CTUID"].astype("string")
    df["ACTI_NOM"] = df["ACTI_NOM"].astype("string")

    unexpected = sorted(
        set(df["ACTI_NOM"].dropna().unique()) - set(H3_CATEGORIES)
    )
    if unexpected:
        raise BuildError(
            f"Assigned request table contains unexpected H3 categories: {unexpected}"
        )

    # The frozen v1 assigned-request artifact stores the parsed creation
    # timestamp as `date`, while the raw 311 source calls it
    # `DDS_DATE_CREATION`. Normalize either schema to the canonical name
    # without modifying the frozen artifact.
    if timestamp_col != "DDS_DATE_CREATION":
        df["DDS_DATE_CREATION"] = df[timestamp_col]

    df["timestamp_local_naive"] = pd.to_datetime(
        df["DDS_DATE_CREATION"], errors="coerce"
    )
    if df["timestamp_local_naive"].isna().any():
        n = int(df["timestamp_local_naive"].isna().sum())
        raise BuildError(
            f"Assigned request table has {n} unparsable creation timestamps "
            f"from column {timestamp_col!r}."
        )

    if df["lon"].isna().any() or df["lat"].isna().any():
        raise BuildError(
            "Assigned request table contains null/non-numeric coordinates."
        )

    df["month"] = df["timestamp_local_naive"].dt.to_period("M")
    outside = ~df["month"].between(FIRST_TARGET_MONTH, LAST_TARGET_MONTH)
    if outside.any():
        sample = df.loc[outside, ["DDS_DATE_CREATION", "month"]].head(10)
        raise BuildError(
            "Assigned request table contains months outside canonical axis:\n"
            + sample.to_string(index=False)
        )

    return df


def reconstruct_panel(
    df: pd.DataFrame,
    node_index: pd.DataFrame,
    graph_index: pd.DataFrame,
    value_col: str | None = None,
) -> np.ndarray:
    node_lookup = {
        str(row.CTUID): int(row.internal_node_index)
        for row in node_index.itertuples(index=False)
    }
    graph_lookup = {
        normalize_month(row.target_period_month): int(row.graph_index)
        for row in graph_index.itertuples(index=False)
    }

    unknown_ctuid = sorted(
        set(df["CTUID"].dropna().astype(str)) - set(node_lookup)
    )
    if unknown_ctuid:
        raise BuildError(
            f"Assigned request CTUID values missing from canonical node index: "
            f"{unknown_ctuid[:20]}"
        )

    if value_col is None:
        grouped = (
            df.groupby(["month", "CTUID"], observed=True)
            .size()
            .rename("count")
            .reset_index()
        )
    else:
        grouped = (
            df.loc[df[value_col].astype(bool)]
            .groupby(["month", "CTUID"], observed=True)
            .size()
            .rename("count")
            .reset_index()
        )

    panel = np.zeros((EXPECTED_SHAPE[0], EXPECTED_SHAPE[1]), dtype=np.float32)

    for row in grouped.itertuples(index=False):
        month = normalize_month(row.month)
        if month not in graph_lookup:
            raise BuildError(f"Grouped month not in canonical graph axis: {month}")
        ctid = str(row.CTUID)
        if ctid not in node_lookup:
            raise BuildError(f"Grouped CTUID not in canonical node axis: {ctid}")
        panel[graph_lookup[month], node_lookup[ctid]] = float(row.count)

    return panel


def verify_assigned_reconstructs_v1(
    assigned: pd.DataFrame,
    node_index: pd.DataFrame,
    graph_index: pd.DataFrame,
    v1_targets: np.ndarray,
    v1_mask: np.ndarray,
) -> dict[str, Any]:
    panel = reconstruct_panel(assigned, node_index, graph_index)
    observed = v1_mask[:, :, 0]

    if not np.array_equal(
        panel[observed],
        v1_targets[:, :, 0][observed],
        equal_nan=False,
    ):
        diff = panel - np.nan_to_num(v1_targets[:, :, 0], nan=0.0)
        where = np.argwhere(observed & (diff != 0))
        preview = [
            {
                "graph_index": int(g),
                "internal_node_index": int(n),
                "assigned_count": float(panel[g, n]),
                "v1_count": float(v1_targets[g, n, 0]),
            }
            for g, n in where[:20]
        ]
        raise BuildError(
            "Assigned request table does not reconstruct frozen H3 v1 exactly. "
            f"First differences: {preview}"
        )

    return {
        "assigned_row_count": int(len(assigned)),
        "fully_observed_assigned_row_count": int(
            (assigned["month"] <= LAST_FULLY_OBSERVED_MONTH).sum()
        ),
        "v1_observed_target_sum": int(v1_targets[v1_mask].sum()),
        "exact_observed_cell_match": True,
    }


def timezone_localize_with_dst_audit(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    naive = out["timestamp_local_naive"]

    # In pandas ambiguous=True selects the DST occurrence, False the standard
    # occurrence. For ordinary timestamps both interpretations are identical.
    local_dst = naive.dt.tz_localize(
        TZ_MONTREAL,
        ambiguous=True,
        nonexistent="NaT",
    )
    local_std = naive.dt.tz_localize(
        TZ_MONTREAL,
        ambiguous=False,
        nonexistent="NaT",
    )

    nonexistent = naive.notna() & local_dst.isna() & local_std.isna()

    dst_ns = local_dst.astype("int64")
    std_ns = local_std.astype("int64")
    ambiguous = (
        local_dst.notna()
        & local_std.notna()
        & (dst_ns != std_ns)
    )

    utc_dst = local_dst.dt.tz_convert("UTC").dt.tz_localize(None)
    utc_std = local_std.dt.tz_convert("UTC").dt.tz_localize(None)

    out["dst_nonexistent_local_time"] = nonexistent.to_numpy(dtype=bool)
    out["dst_ambiguous_local_time"] = ambiguous.to_numpy(dtype=bool)

    out["timestamp_utc"] = utc_dst.mask(ambiguous | nonexistent)
    out["timestamp_utc_dst_interpretation"] = utc_dst.mask(~ambiguous)
    out["timestamp_utc_standard_interpretation"] = utc_std.mask(~ambiguous)

    return out


def era5_path_for_month(era5_root: Path, month: pd.Period) -> Path:
    """Return the canonical hourly ERA5-Land ARCO monthly file."""
    return (
        era5_root
        / "arco"
        / f"year={month.year:04d}"
        / f"month={month.month:02d}"
        / f"era5_land_arco_{month.year:04d}_{month.month:02d}.nc"
    )


def months_needed_for_times(series_list: list[pd.Series]) -> set[pd.Period]:
    months: set[pd.Period] = set()
    for s in series_list:
        valid = pd.to_datetime(s, errors="coerce").dropna()
        for value in valid:
            months.add(pd.Period(value, freq="M"))
    return months


def load_era5_t2m(
    era5_root: Path,
    months: set[pd.Period],
    root: Path,
) -> tuple[dict[pd.Period, xr.DataArray], list[dict[str, Any]]]:
    """
    Load hourly ERA5-Land 2 m temperature from the canonical ARCO archive.

    The ARCO files use:
      variable: 2m_temperature
      time coordinate: time

    A legacy one-off Montréal file used:
      variable: t2m
      time coordinate: valid_time

    For internal consistency this loader accepts either schema but normalizes
    the DataArray to `t2m` with a `valid_time` coordinate. The canonical build
    is expected to resolve to ARCO files.
    """
    datasets: dict[pd.Period, xr.DataArray] = {}
    provenance: list[dict[str, Any]] = []

    for month in sorted(months):
        path = era5_path_for_month(era5_root, month)
        if not path.exists():
            raise BuildError(
                f"Required ERA5-Land ARCO file is missing for {month}:\\n  {path}"
            )

        with xr.open_dataset(path) as ds:
            if "2m_temperature" in ds.data_vars:
                source_var = "2m_temperature"
            elif "t2m" in ds.data_vars:
                source_var = "t2m"
            else:
                raise BuildError(
                    f"{path}: missing 2m_temperature/t2m variable; "
                    f"available={list(ds.data_vars)}"
                )

            da = ds[source_var]

            if "time" in da.dims or "time" in da.coords:
                time_name = "time"
            elif "valid_time" in da.dims or "valid_time" in da.coords:
                time_name = "valid_time"
            else:
                raise BuildError(
                    f"{path}: temperature variable has no time/valid_time "
                    f"coordinate; dims={da.dims}, coords={list(da.coords)}"
                )

            units = da.attrs.get("units")
            if units != "K":
                raise BuildError(
                    f"{path}: {source_var} units are {units!r}, expected 'K'"
                )

            required_spatial = {"latitude", "longitude"}
            if not required_spatial.issubset(set(da.dims) | set(da.coords)):
                raise BuildError(
                    f"{path}: temperature dims/coords do not include "
                    f"{required_spatial}; dims={da.dims}, coords={list(da.coords)}"
                )

            if time_name != "valid_time":
                da = da.rename({time_name: "valid_time"})
            if source_var != "t2m":
                da = da.rename("t2m")

            # Validate complete hourly month coverage.
            expected_start = pd.Timestamp(month.start_time)
            expected_end = (
                pd.Timestamp((month + 1).start_time) - pd.Timedelta(hours=1)
            )
            times = pd.DatetimeIndex(
                pd.to_datetime(da["valid_time"].values)
            )
            expected_hours = int(
                (
                    pd.Timestamp((month + 1).start_time)
                    - pd.Timestamp(month.start_time)
                ).total_seconds()
                // 3600
            )
            if len(times) != expected_hours:
                raise BuildError(
                    f"{path}: incomplete hourly axis for {month}: "
                    f"{len(times)} != {expected_hours}"
                )
            if times[0] != expected_start or times[-1] != expected_end:
                raise BuildError(
                    f"{path}: unexpected time bounds for {month}: "
                    f"{times[0]} -> {times[-1]}, expected "
                    f"{expected_start} -> {expected_end}"
                )
            if times.has_duplicates:
                raise BuildError(f"{path}: duplicated hourly timestamps")
            if not times.is_monotonic_increasing:
                raise BuildError(f"{path}: non-monotonic hourly time axis")

            loaded = da.load()
            datasets[month] = loaded

        provenance.append(
            {
                **file_record(path, root, with_sha=True),
                "month": str(month),
                "source_variable": source_var,
                "internal_variable": "t2m",
                "source_time_coordinate": time_name,
                "internal_time_coordinate": "valid_time",
                "units": "K",
                "source_family": "ERA5-Land ARCO hourly Montréal subset",
            }
        )

    return datasets, provenance

def interp_t2m_for_series(
    times_utc_naive: pd.Series,
    lats: pd.Series,
    lons: pd.Series,
    era5: dict[pd.Period, xr.DataArray],
) -> np.ndarray:
    """
    Linearly interpolate t2m at exact UTC request times and request locations.

    Each query is grouped by its UTC calendar month. For exact-time queries in
    the final hour of a month (for example 23:41 UTC), linear interpolation
    requires the next month's 00:00 UTC sample. If the next month is loaded,
    append exactly its first hourly slice to the current month's DataArray.

    No nearest-hour fallback is used: if the required support month is absent,
    interpolation remains NaN and the later coverage gate fails closed.
    """
    n = len(times_utc_naive)
    result = np.full(n, np.nan, dtype=np.float64)

    parsed_times = pd.to_datetime(times_utc_naive, errors="coerce")
    parsed_lats = pd.to_numeric(lats, errors="coerce")
    parsed_lons = pd.to_numeric(lons, errors="coerce")

    valid = (
        parsed_times.notna().to_numpy()
        & parsed_lats.notna().to_numpy()
        & parsed_lons.notna().to_numpy()
    )
    idx_all = np.flatnonzero(valid)
    if len(idx_all) == 0:
        return result

    times = parsed_times.iloc[idx_all].reset_index(drop=True)
    latv = parsed_lats.iloc[idx_all].to_numpy(dtype=float)
    lonv = parsed_lons.iloc[idx_all].to_numpy(dtype=float)

    month_keys = times.dt.to_period("M")
    month_array = month_keys.to_numpy()

    for month in sorted(month_keys.unique()):
        local_positions = np.flatnonzero(month_array == month)
        original_positions = idx_all[local_positions]

        da = era5.get(month)
        if da is None:
            raise BuildError(f"ERA5 data not loaded for required month {month}")

        # Add the first hour of the next month as interpolation support.
        next_month = month + 1
        next_da = era5.get(next_month)
        if next_da is not None:
            next_first = next_da.isel(valid_time=slice(0, 1))
            # `da` and `next_first` are DataArray objects, so Dataset-only
            # concat arguments such as data_vars/compat are invalid here.
            # A plain coordinate-aligned concat is sufficient.
            da_interp = xr.concat(
                [da, next_first],
                dim="valid_time",
            )
        else:
            da_interp = da

        q_time = xr.DataArray(
            times.iloc[local_positions].to_numpy(dtype="datetime64[ns]"),
            dims="points",
        )
        q_lat = xr.DataArray(latv[local_positions], dims="points")
        q_lon = xr.DataArray(lonv[local_positions], dims="points")

        try:
            values = da_interp.interp(
                valid_time=q_time,
                latitude=q_lat,
                longitude=q_lon,
                method="linear",
            ).to_numpy()
        except Exception as exc:
            raise BuildError(
                f"ERA5 interpolation failed for {month}: {exc}"
            ) from exc

        values = np.asarray(values, dtype=np.float64).reshape(-1)
        result[original_positions] = values

    return result

def nearest_grid_metadata(
    lat: np.ndarray,
    lon: np.ndarray,
    sample_da: xr.DataArray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    grid_lat = np.asarray(sample_da["latitude"].values, dtype=float)
    grid_lon = np.asarray(sample_da["longitude"].values, dtype=float)

    nearest_lat = grid_lat[
        np.abs(lat[:, None] - grid_lat[None, :]).argmin(axis=1)
    ]
    nearest_lon = grid_lon[
        np.abs(lon[:, None] - grid_lon[None, :]).argmin(axis=1)
    ]

    # Haversine distance.
    earth_km = 6371.0088
    lat1 = np.radians(lat)
    lat2 = np.radians(nearest_lat)
    dlat = lat2 - lat1
    dlon = np.radians(nearest_lon - lon)
    a = (
        np.sin(dlat / 2.0) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    )
    dist = 2.0 * earth_km * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))
    return nearest_lat, nearest_lon, dist


def add_weather_matches(
    df: pd.DataFrame,
    era5_root: Path,
    root: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    out = timezone_localize_with_dst_audit(df)

    slippery = out["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
    target_month_observed = out["month"] <= LAST_FULLY_OBSERVED_MONTH

    # May 2026 is fully masked by the frozen H3 contract. Do not require or
    # fabricate weather for a target month that cannot contribute a label.
    weather_eligible = slippery & target_month_observed
    weather_rows = out.loc[weather_eligible].copy()

    primary_times = weather_rows["timestamp_utc"]
    dst_times = weather_rows["timestamp_utc_dst_interpretation"]
    std_times = weather_rows["timestamp_utc_standard_interpretation"]

    shifted_primary = [
        primary_times - pd.Timedelta(hours=h)
        for h in range(0, 7)
    ]

    # Linear interpolation at xx:MM:SS needs the following hourly ERA5 sample.
    # At 23:MM:SS UTC that sample belongs to the next calendar month, so include
    # +1 h support timestamps when deciding which monthly ARCO files to load.
    interpolation_series = shifted_primary + [dst_times, std_times]
    forward_support_series = [
        s + pd.Timedelta(hours=1) for s in interpolation_series
    ]
    needed_months = months_needed_for_times(
        interpolation_series + forward_support_series
    )
    era5, era5_provenance = load_era5_t2m(
        era5_root, needed_months, root
    )
    if not era5:
        raise BuildError("No ERA5 data loaded.")

    lat = weather_rows["lat"]
    lon = weather_rows["lon"]

    exact_k = interp_t2m_for_series(primary_times, lat, lon, era5)
    dst_k = interp_t2m_for_series(dst_times, lat, lon, era5)
    std_k = interp_t2m_for_series(std_times, lat, lon, era5)

    rolling_k: list[np.ndarray] = []
    for h in range(0, 7):
        rolling_k.append(
            interp_t2m_for_series(
                primary_times - pd.Timedelta(hours=h),
                lat,
                lon,
                era5,
            )
        )

    exact_c = exact_k - 273.15
    dst_c = dst_k - 273.15
    std_c = std_k - 273.15

    stack_3h = np.vstack(rolling_k[:4]) - 273.15
    stack_6h = np.vstack(rolling_k[:7]) - 273.15

    with np.errstate(all="ignore"):
        min_3h_c = np.nanmin(stack_3h, axis=0)
        min_6h_c = np.nanmin(stack_6h, axis=0)

    all_nan_3 = np.isnan(stack_3h).all(axis=0)
    all_nan_6 = np.isnan(stack_6h).all(axis=0)
    min_3h_c[all_nan_3] = np.nan
    min_6h_c[all_nan_6] = np.nan

    out["t2m_at_request_C"] = np.nan
    out["min_t2m_previous_3h_C"] = np.nan
    out["min_t2m_previous_6h_C"] = np.nan
    out["t2m_dst_interpretation_C"] = np.nan
    out["t2m_standard_interpretation_C"] = np.nan

    out.loc[weather_rows.index, "t2m_at_request_C"] = exact_c
    out.loc[weather_rows.index, "min_t2m_previous_3h_C"] = min_3h_c
    out.loc[weather_rows.index, "min_t2m_previous_6h_C"] = min_6h_c
    out.loc[weather_rows.index, "t2m_dst_interpretation_C"] = dst_c
    out.loc[weather_rows.index, "t2m_standard_interpretation_C"] = std_c

    sample_da = next(iter(era5.values()))
    nlat, nlon, ndist = nearest_grid_metadata(
        weather_rows["lat"].to_numpy(dtype=float),
        weather_rows["lon"].to_numpy(dtype=float),
        sample_da,
    )
    out["era5_nearest_grid_lat"] = np.nan
    out["era5_nearest_grid_lon"] = np.nan
    out["era5_nearest_grid_distance_km"] = np.nan
    out.loc[weather_rows.index, "era5_nearest_grid_lat"] = nlat
    out.loc[weather_rows.index, "era5_nearest_grid_lon"] = nlon
    out.loc[weather_rows.index, "era5_nearest_grid_distance_km"] = ndist

    out["weather_required_for_v2"] = weather_eligible.to_numpy(dtype=bool)
    out["era5_interpolation_method"] = np.select(
        [
            weather_eligible.to_numpy(dtype=bool),
            (
                slippery
                & ~target_month_observed
            ).to_numpy(dtype=bool),
        ],
        [
            "linear_time_bilinear_space",
            "not_required_fully_masked_target_month",
        ],
        default="not_required_for_snow_removal",
    )

    return out, era5_provenance


def apply_v2_retention_policy(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    out["retained_v2"] = False
    out["retention_reason"] = ""

    target_month_observed = out["month"] <= LAST_FULLY_OBSERVED_MONTH
    masked_partial = ~target_month_observed

    # The frozen v1 mask makes May 2026 non-target data. We preserve those
    # request rows for provenance but do not adjudicate them into v2 labels.
    out.loc[masked_partial, "retention_reason"] = (
        "fully_masked_partial_target_month_not_adjudicated"
    )

    active = target_month_observed
    snow = active & out["ACTI_NOM"].eq(SNOW_REMOVAL_CATEGORY)
    slippery = active & out["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
    ambiguous = out["dst_ambiguous_local_time"].astype(bool)
    nonexistent = out["dst_nonexistent_local_time"].astype(bool)
    ordinary = slippery & ~ambiguous & ~nonexistent

    out.loc[snow, "retained_v2"] = True
    out.loc[snow, "retention_reason"] = "snow_removal_category_retained_directly"

    ordinary_valid = ordinary & out["t2m_at_request_C"].notna()
    ordinary_missing = ordinary & out["t2m_at_request_C"].isna()

    ordinary_freezing = (
        ordinary_valid
        & (out["t2m_at_request_C"] < FREEZING_THRESHOLD_C)
    )
    ordinary_nonfreezing = ordinary_valid & ~ordinary_freezing

    out.loc[ordinary_freezing, "retained_v2"] = True
    out.loc[ordinary_freezing, "retention_reason"] = "slippery_exact_t2m_below_0C"
    out.loc[ordinary_nonfreezing, "retention_reason"] = (
        "slippery_exact_t2m_at_or_above_0C"
    )
    out.loc[ordinary_missing, "retention_reason"] = "slippery_missing_era5_match"

    amb = slippery & ambiguous
    amb_both_valid = (
        amb
        & out["t2m_dst_interpretation_C"].notna()
        & out["t2m_standard_interpretation_C"].notna()
    )
    amb_both_freezing = (
        amb_both_valid
        & (out["t2m_dst_interpretation_C"] < FREEZING_THRESHOLD_C)
        & (out["t2m_standard_interpretation_C"] < FREEZING_THRESHOLD_C)
    )
    amb_both_nonfreezing = (
        amb_both_valid
        & (out["t2m_dst_interpretation_C"] >= FREEZING_THRESHOLD_C)
        & (out["t2m_standard_interpretation_C"] >= FREEZING_THRESHOLD_C)
    )
    amb_disagree = amb_both_valid & ~amb_both_freezing & ~amb_both_nonfreezing
    amb_missing = amb & ~amb_both_valid

    out.loc[amb_both_freezing, "retained_v2"] = True
    out.loc[amb_both_freezing, "retention_reason"] = (
        "slippery_dst_ambiguous_both_interpretations_below_0C"
    )
    out.loc[amb_both_nonfreezing, "retention_reason"] = (
        "slippery_dst_ambiguous_both_interpretations_at_or_above_0C"
    )
    out.loc[amb_disagree, "retention_reason"] = (
        "slippery_dst_ambiguous_temperature_classification_disagrees_"
        "conservative_reject"
    )
    out.loc[amb_missing, "retention_reason"] = (
        "slippery_dst_ambiguous_missing_weather_conservative_reject"
    )

    nonexist = slippery & nonexistent
    out.loc[nonexist, "retention_reason"] = (
        "slippery_dst_nonexistent_local_time_conservative_reject"
    )

    if (out["retention_reason"] == "").any():
        sample = out.loc[
            out["retention_reason"] == "",
            ["ACTI_NOM", "DDS_DATE_CREATION", "month"],
        ].head(20)
        raise BuildError(
            "Some H3 requests were not adjudicated by the v2 retention policy:\\n"
            + sample.to_string(index=False)
        )

    return out

def assert_weather_coverage(df: pd.DataFrame) -> dict[str, Any]:
    slippery = df["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
    full = df["month"] <= LAST_FULLY_OBSERVED_MONTH
    ordinary = (
        slippery
        & full
        & ~df["dst_ambiguous_local_time"].astype(bool)
        & ~df["dst_nonexistent_local_time"].astype(bool)
    )
    missing = ordinary & df["t2m_at_request_C"].isna()

    if missing.any():
        sample = df.loc[
            missing,
            ["ACTI_NOM", "DDS_DATE_CREATION", "lat", "lon", "CTUID"],
        ].head(20)
        raise BuildError(
            f"{int(missing.sum())} fully observed ordinary slippery requests "
            "have no ERA5 t2m match. Refusing candidate build.\n"
            + sample.to_string(index=False)
        )

    ambiguous_full = slippery & full & df["dst_ambiguous_local_time"].astype(bool)
    ambiguous_missing = ambiguous_full & (
        df["t2m_dst_interpretation_C"].isna()
        | df["t2m_standard_interpretation_C"].isna()
    )

    # Ambiguous/missing rows are retained in the forensic output and
    # conservatively rejected by policy; they do not fail the build.
    nonexistent_full = (
        slippery
        & full
        & df["dst_nonexistent_local_time"].astype(bool)
    )

    return {
        "fully_observed_ordinary_slippery_requests": int(ordinary.sum()),
        "fully_observed_ordinary_missing_era5": int(missing.sum()),
        "fully_observed_dst_ambiguous_slippery_requests": int(
            ambiguous_full.sum()
        ),
        "fully_observed_dst_ambiguous_missing_one_or_both_weather_matches": int(
            ambiguous_missing.sum()
        ),
        "fully_observed_dst_nonexistent_slippery_requests": int(
            nonexistent_full.sum()
        ),
    }


def build_candidate_tensor(
    df: pd.DataFrame,
    node_index: pd.DataFrame,
    graph_index: pd.DataFrame,
    v1_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    panel = reconstruct_panel(
        df,
        node_index,
        graph_index,
        value_col="retained_v2",
    )

    mask = v1_mask.copy()
    targets = panel[:, :, None].astype(np.float32)
    targets[~mask] = np.nan

    if targets.shape != EXPECTED_SHAPE:
        raise BuildError(f"Built target shape {targets.shape} != {EXPECTED_SHAPE}")
    if targets.dtype != np.float32:
        raise BuildError("Built targets are not float32")
    if mask.dtype != np.bool_:
        raise BuildError("Built target mask is not bool")

    return targets, mask


def make_category_retention(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for category in H3_CATEGORIES:
        x = df.loc[df["ACTI_NOM"].eq(category)]
        full = x.loc[x["month"] <= LAST_FULLY_OBSERVED_MONTH]
        slippery = category in SLIPPERY_CATEGORIES

        rows.append(
            {
                "ACTI_NOM": category,
                "all_rows": int(len(x)),
                "fully_observed_rows": int(len(full)),
                "retained_v2_fully_observed": int(
                    full["retained_v2"].sum()
                ),
                "retention_rate_fully_observed": (
                    float(full["retained_v2"].mean())
                    if len(full)
                    else math.nan
                ),
                "exact_t2m_below_0C_fully_observed": (
                    int((full["t2m_at_request_C"] < 0).sum())
                    if slippery
                    else None
                ),
                "previous_3h_min_below_0C_fully_observed": (
                    int((full["min_t2m_previous_3h_C"] < 0).sum())
                    if slippery
                    else None
                ),
                "previous_6h_min_below_0C_fully_observed": (
                    int((full["min_t2m_previous_6h_C"] < 0).sum())
                    if slippery
                    else None
                ),
                "dst_ambiguous_fully_observed": int(
                    full["dst_ambiguous_local_time"].sum()
                ),
                "dst_nonexistent_fully_observed": int(
                    full["dst_nonexistent_local_time"].sum()
                ),
            }
        )
    return pd.DataFrame(rows)


def make_monthly_retention(df: pd.DataFrame) -> pd.DataFrame:
    x = df.copy()
    x["calendar_month"] = x["month"].astype(str)

    out = (
        x.groupby("calendar_month", observed=True)
        .agg(
            v1_request_count=("retained_v2", "size"),
            v2_retained_count=("retained_v2", "sum"),
            dst_ambiguous_count=("dst_ambiguous_local_time", "sum"),
            dst_nonexistent_count=("dst_nonexistent_local_time", "sum"),
        )
        .reset_index()
    )
    out["removed_count"] = (
        out["v1_request_count"] - out["v2_retained_count"]
    )
    out["retention_rate"] = (
        out["v2_retained_count"] / out["v1_request_count"]
    )
    out["target_month_observed"] = (
        pd.PeriodIndex(out["calendar_month"], freq="M")
        <= LAST_FULLY_OBSERVED_MONTH
    )
    return out


def make_temperature_distribution(df: pd.DataFrame) -> pd.DataFrame:
    slippery = df.loc[
        df["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
        & df["t2m_at_request_C"].notna()
    ].copy()

    bins = [-np.inf, -20, -10, -5, -2, 0, 2, 5, 10, np.inf]
    labels = [
        "<-20",
        "[-20,-10)",
        "[-10,-5)",
        "[-5,-2)",
        "[-2,0)",
        "[0,2)",
        "[2,5)",
        "[5,10)",
        ">=10",
    ]
    slippery["temperature_bin_C"] = pd.cut(
        slippery["t2m_at_request_C"],
        bins=bins,
        labels=labels,
        right=False,
    )
    return (
        slippery.groupby(
            ["ACTI_NOM", "temperature_bin_C"],
            observed=False,
        )
        .size()
        .rename("request_count")
        .reset_index()
    )


def build_contract(
    target_sum_observed: int,
) -> dict[str, Any]:
    return {
        "artifact_id": "H3_weather_conditioned_311_candidate_v2",
        "status": "CANDIDATE_PENDING_INDEPENDENT_AUDIT",
        "hazard_id": "winter_snow_ice",
        "target_name": "weather_conditioned_winter_surface_burden_311_count",
        "target_horizon": "next_1_month",
        "semantic_definition": (
            "Monthly geocoded Montréal 311 reported winter-surface burden. "
            "Opération déneigement requests are retained directly. "
            "Trottoir glissant and Chaussée glissante requests are retained "
            "only when matched ERA5-Land 2 m air temperature at request time "
            "is below 0 degrees C, with explicit conservative DST handling."
        ),
        "source_ontology": {
            "included_nature": ["Requete"],
            "included_ACTI_NOM": list(H3_CATEGORIES),
            "category_policy": {
                SNOW_REMOVAL_CATEGORY: "retain_directly",
                "Trottoir glissant": "retain_if_matched_t2m_C_lt_0",
                "Chaussée glissante": "retain_if_matched_t2m_C_lt_0",
            },
        },
        "weather_conditioning": {
            "source": "ERA5-Land ARCO hourly 2m_temperature",
            "source_variable": "2m_temperature",
            "internal_variable": "t2m",
            "source_units": "K",
            "working_units": "degrees_C",
            "threshold_C": FREEZING_THRESHOLD_C,
            "threshold_operator": "<",
            "interpolation": "linear_time_bilinear_space",
            "month_boundary_support": (
                "for UTC request times in a month's final hour, append the "
                "next month's 00:00 UTC ARCO slice so exact-time linear "
                "interpolation crosses the month boundary correctly"
            ),
            "nearest_hour_fallback": False,
            "primary_rule_uses": "temperature at exact request timestamp",
            "diagnostic_only": [
                "minimum interpolated t2m over request time and preceding 3h",
                "minimum interpolated t2m over request time and preceding 6h",
            ],
            "required_weather_period": "through 2026-04 only",
            "reason_no_2026_05_temperature_required": (
                "May 2026 is fully masked by the inherited H3 v1 target mask"
            ),
        },
        "time_semantics": {
            "311_field": "DDS_DATE_CREATION",
            "source_has_explicit_timezone_offset": False,
            "interpretation": "Montréal civil time",
            "iana_timezone": TZ_MONTREAL,
            "era5_time_basis": "UTC",
            "conversion": "America/Toronto -> UTC",
            "evidence_note": (
                "Timezone interpretation is empirically supported by the "
                "telephone-associated 311 hourly distribution; it is not "
                "claimed to be explicitly encoded in DDS_DATE_CREATION."
            ),
            "dst_policy": {
                "ordinary": "unique America/Toronto localization",
                "fall_back_ambiguous": (
                    "evaluate both DST and standard-time interpretations; "
                    "retain slippery request only if both are below 0C"
                ),
                "spring_forward_nonexistent": (
                    "conservative rejection with explicit audit flag"
                ),
            },
        },
        "assigned_request_artifact_schema": {
            "frozen_v1_timestamp_column": "date",
            "raw_311_timestamp_column": "DDS_DATE_CREATION",
            "normalization": (
                "the frozen assigned-request `date` column is copied in memory "
                "to canonical DDS_DATE_CREATION for v2 processing"
            ),
        },
        "spatial_semantics": {
            "spatial_unit": "canonical_484_census_tract_cohort",
            "assignment": (
                "reuse exact H3 v1 assigned-request CTUID mapping after "
                "independent reconstruction of frozen H3 v1 target"
            ),
            "weather_location": "311 request lon/lat",
        },
        "season_policy": {
            "target_is_all_calendar_months": True,
            "hard_winter_month_filter": False,
        },
        "tensor_contract": {
            "shape": list(EXPECTED_SHAPE),
            "dtype": "float32",
            "axis_0": "graph_index in frozen H3 v1 graph_sample_index.parquet",
            "axis_1": "internal_node_index in frozen H3 v1 node_index.parquet",
            "axis_2": ["weather_conditioned_winter_surface_burden_311_count"],
            "observed_target_sum": target_sum_observed,
        },
        "missingness_contract": {
            "target_mask_dtype": "bool",
            "mask_is_exact_copy_of_H3_v1": True,
            "observed_zero_is_valid_target": True,
            "off_season_zero_is_valid_target": True,
            "masked_target_value": "NaN",
            "latest_partial_raw_month_is_masked": True,
            "partial_masked_month": str(PARTIAL_MASKED_MONTH),
        },
        "versioning": {
            "H3_v1_is_modified": False,
            "v2_is_new_semantic_target": True,
            "reason": (
                "weather-conditioning changes the ontology of slippery "
                "surface requests and therefore requires a new target version"
            ),
        },
    }


def write_candidate_outputs(
    tmp_candidate: Path,
    tmp_forensic: Path,
    root: Path,
    assigned_path: Path,
    raw_311: Path,
    era5_provenance: list[dict[str, Any]],
    df: pd.DataFrame,
    node_index: pd.DataFrame,
    graph_index: pd.DataFrame,
    targets: np.ndarray,
    mask: np.ndarray,
    v1_reconstruction: dict[str, Any],
    weather_coverage: dict[str, Any],
    v1_dir: Path,
    raw_311_expected_sha: str | None,
    raw_311_actual_sha: str | None,
) -> None:
    tmp_candidate.mkdir(parents=True, exist_ok=True)
    tmp_forensic.mkdir(parents=True, exist_ok=True)

    np.save(tmp_candidate / "targets.npy", targets, allow_pickle=False)
    np.save(tmp_candidate / "target_mask.npy", mask, allow_pickle=False)

    node_index.to_parquet(tmp_candidate / "node_index.parquet", index=False)
    graph_index.to_parquet(
        tmp_candidate / "graph_sample_index.parquet",
        index=False,
    )

    observed_sum = int(targets[mask].sum())
    contract = build_contract(observed_sum)
    json_dump(tmp_candidate / "target_contract.json", contract)

    assigned_record = file_record(assigned_path, root, with_sha=True)
    raw_record = file_record(raw_311, root, with_sha=False)
    if raw_311_actual_sha is not None:
        raw_record["sha256"] = raw_311_actual_sha
    if raw_311_expected_sha is not None:
        raw_record["frozen_v1_expected_sha256"] = raw_311_expected_sha
        raw_record["matches_frozen_v1_provenance"] = (
            raw_311_actual_sha == raw_311_expected_sha
            if raw_311_actual_sha is not None
            else None
        )

    provenance = {
        "builder": {
            "script": relpath(Path(__file__), root),
            "script_version": SCRIPT_VERSION,
            "script_sha256": sha256_file(Path(__file__).resolve()),
        },
        "frozen_h3_v1": {
            "path": relpath(v1_dir, root),
            "sha256_manifest": file_record(
                v1_dir / "SHA256SUMS", root, with_sha=True
            ),
            "role": (
                "read-only source of canonical axes, mask, and spatial "
                "assignment semantics"
            ),
        },
        "raw_311": raw_record,
        "assigned_h3_v1_requests": assigned_record,
        "era5_land_drivers": era5_provenance,
    }
    json_dump(tmp_candidate / "source_provenance.json", provenance)

    category_retention = make_category_retention(df)
    monthly_retention = make_monthly_retention(df)
    temperature_distribution = make_temperature_distribution(df)

    dst_audit = df.loc[
        df["dst_ambiguous_local_time"]
        | df["dst_nonexistent_local_time"],
        [
            c
            for c in [
                "ID_UNIQUE",
                "ACTI_NOM",
                "DDS_DATE_CREATION",
                "timestamp_local_naive",
                "timestamp_utc",
                "timestamp_utc_dst_interpretation",
                "timestamp_utc_standard_interpretation",
                "CTUID",
                "lon",
                "lat",
                "dst_ambiguous_local_time",
                "dst_nonexistent_local_time",
                "t2m_at_request_C",
                "t2m_dst_interpretation_C",
                "t2m_standard_interpretation_C",
                "retained_v2",
                "retention_reason",
            ]
            if c in df.columns
        ],
    ].copy()

    request_columns = [
        c
        for c in [
            "ID_UNIQUE",
            "ACTI_NOM",
            "DDS_DATE_CREATION",
            "timestamp_local_naive",
            "timestamp_utc",
            "timestamp_utc_dst_interpretation",
            "timestamp_utc_standard_interpretation",
            "month",
            "CTUID",
            "lon",
            "lat",
            "weather_required_for_v2",
            "era5_interpolation_method",
            "era5_nearest_grid_lat",
            "era5_nearest_grid_lon",
            "era5_nearest_grid_distance_km",
            "t2m_at_request_C",
            "min_t2m_previous_3h_C",
            "min_t2m_previous_6h_C",
            "t2m_dst_interpretation_C",
            "t2m_standard_interpretation_C",
            "dst_ambiguous_local_time",
            "dst_nonexistent_local_time",
            "retained_v2",
            "retention_reason",
        ]
        if c in df.columns
    ]

    request_out = df[request_columns].copy()
    request_out["month"] = request_out["month"].astype(str)
    request_out.to_parquet(
        tmp_forensic / "request_level_weather_match.parquet",
        index=False,
    )
    category_retention.to_csv(
        tmp_forensic / "category_retention.csv",
        index=False,
    )
    monthly_retention.to_csv(
        tmp_forensic / "monthly_retention.csv",
        index=False,
    )
    temperature_distribution.to_csv(
        tmp_forensic / "temperature_distribution.csv",
        index=False,
    )
    dst_audit.to_csv(
        tmp_forensic / "dst_timestamp_audit.csv",
        index=False,
    )

    slippery = df["ACTI_NOM"].isin(SLIPPERY_CATEGORIES)
    full = df["month"] <= LAST_FULLY_OBSERVED_MONTH

    reasons = (
        df.groupby("retention_reason", dropna=False)
        .size()
        .sort_values(ascending=False)
        .to_dict()
    )

    weather_summary = {
        "script_version": SCRIPT_VERSION,
        "request_rows_all": int(len(df)),
        "request_rows_fully_observed": int(full.sum()),
        "slippery_rows_all": int(slippery.sum()),
        "slippery_rows_fully_observed": int((slippery & full).sum()),
        "retained_rows_fully_observed": int(
            (df["retained_v2"] & full).sum()
        ),
        "v1_observed_target_sum": int(v1_reconstruction["v1_observed_target_sum"]),
        "v2_observed_target_sum": observed_sum,
        "removed_from_v1_observed_target": int(
            v1_reconstruction["v1_observed_target_sum"] - observed_sum
        ),
        "retention_reasons_all_rows": {
            str(k): int(v) for k, v in reasons.items()
        },
        "weather_coverage": weather_coverage,
        "temperature_summary_C_fully_observed_slippery": {},
        "dst": {
            "ambiguous_all_h3_rows": int(
                df["dst_ambiguous_local_time"].sum()
            ),
            "nonexistent_all_h3_rows": int(
                df["dst_nonexistent_local_time"].sum()
            ),
            "ambiguous_slippery_fully_observed": int(
                (
                    slippery
                    & full
                    & df["dst_ambiguous_local_time"]
                ).sum()
            ),
            "nonexistent_slippery_fully_observed": int(
                (
                    slippery
                    & full
                    & df["dst_nonexistent_local_time"]
                ).sum()
            ),
        },
    }

    temp = df.loc[
        slippery & full & df["t2m_at_request_C"].notna(),
        "t2m_at_request_C",
    ]
    if len(temp):
        weather_summary["temperature_summary_C_fully_observed_slippery"] = {
            "n": int(len(temp)),
            "min": float(temp.min()),
            "p01": float(temp.quantile(0.01)),
            "p05": float(temp.quantile(0.05)),
            "p25": float(temp.quantile(0.25)),
            "median": float(temp.median()),
            "p75": float(temp.quantile(0.75)),
            "p95": float(temp.quantile(0.95)),
            "p99": float(temp.quantile(0.99)),
            "max": float(temp.max()),
        }

    json_dump(
        tmp_forensic / "weather_match_summary.json",
        weather_summary,
    )

    audit = {
        "artifact_id": "H3_weather_conditioned_311_candidate_v2",
        "builder_status": "PASS_BUILT_PENDING_INDEPENDENT_AUDIT_07",
        "v1_reconstruction": v1_reconstruction,
        "weather_coverage": weather_coverage,
        "candidate": {
            "shape": list(targets.shape),
            "mask_shape": list(mask.shape),
            "target_dtype": str(targets.dtype),
            "mask_dtype": str(mask.dtype),
            "observed_target_sum": observed_sum,
            "finite_where_mask_true": bool(np.isfinite(targets[mask]).all()),
            "nan_where_mask_false": bool(np.isnan(targets[~mask]).all()),
            "mask_exactly_equals_h3_v1": True,
            "first_target_month": str(FIRST_TARGET_MONTH),
            "last_target_month": str(LAST_TARGET_MONTH),
            "partial_masked_month": str(PARTIAL_MASKED_MONTH),
        },
        "semantics": {
            "snow_removal_direct_retention": True,
            "slippery_exact_t2m_threshold_C": FREEZING_THRESHOLD_C,
            "slippery_threshold_operator": "<",
            "timezone": TZ_MONTREAL,
            "era5_interpolation": "linear_time_bilinear_space",
            "previous_3h_6h_temperature_used_for_primary_target": False,
        },
    }
    json_dump(tmp_candidate / "audit.json", audit)

    # Candidate-local fingerprints. This is not a freeze manifest; Audit 07
    # should independently verify/reconstruct these outputs.
    fingerprints = {}
    for p in sorted(tmp_candidate.rglob("*")):
        if p.is_file():
            fingerprints[str(p.relative_to(tmp_candidate))] = sha256_file(p)
    json_dump(
        tmp_candidate / "candidate_output_sha256.json",
        fingerprints,
    )

    forensic_fingerprints = {}
    for p in sorted(tmp_forensic.rglob("*")):
        if p.is_file():
            forensic_fingerprints[str(p.relative_to(tmp_forensic))] = (
                sha256_file(p)
            )
    json_dump(
        tmp_forensic / "derived_output_sha256.json",
        forensic_fingerprints,
    )


def main() -> int:
    args = parse_args()
    root = detect_root(args.root)

    v1_dir = root / V1_TARGET_REL
    assigned_path = resolve_under_root(
        root, args.assigned_requests, V1_ASSIGNED_REL
    )
    era5_root = resolve_under_root(root, args.era5_root, ERA5_RAW_REL)
    forensic_out = resolve_under_root(
        root, args.forensic_output, FORENSIC_OUT_REL
    )
    candidate_out = resolve_under_root(
        root, args.candidate_output, CANDIDATE_OUT_REL
    )
    raw_311 = root / RAW_311_REL

    print("=" * 72)
    print("H3 WEATHER-CONDITIONED 311 CANDIDATE v2")
    print("=" * 72)
    print(f"root:          {root}")
    print(f"frozen H3 v1: {v1_dir}")
    print(f"assigned:      {assigned_path}")
    print(f"ERA5 root:     {era5_root}")
    print(f"forensic out:  {forensic_out}")
    print(f"candidate out: {candidate_out}")

    tmp_forensic: Path | None = None
    tmp_candidate: Path | None = None

    try:
        print("\n[1/8] Verifying frozen H3 v1 SHA256 manifest...")
        v1_hashes_before = verify_sha256_manifest(v1_dir)
        print(f"[PASS] verified {len(v1_hashes_before)} frozen H3 v1 files")

        print("\n[2/8] Loading frozen H3 v1 axes/target/mask...")
        node_index, graph_index, v1_targets, v1_mask = load_v1_axes_and_target(
            v1_dir
        )
        print("[PASS] canonical 53 x 484 x 1 H3 v1 contract")

        print("\n[3/8] Verifying raw 311 provenance and loading v1 assigned requests...")
        source_provenance = json.loads(
            (v1_dir / "source_provenance.json").read_text(encoding="utf-8")
        )
        raw_311_expected_sha = (
            source_provenance.get("raw_311", {}).get("sha256")
        )

        if not raw_311.exists():
            raise BuildError(f"Missing raw 311 source: {raw_311}")

        raw_311_actual_sha: str | None
        if args.skip_raw_311_hash_check:
            raw_311_actual_sha = None
            print("[WARN] raw 311 SHA256 verification skipped by explicit flag")
        else:
            raw_311_actual_sha = sha256_file(raw_311)
            if (
                raw_311_expected_sha
                and raw_311_actual_sha != raw_311_expected_sha
            ):
                raise BuildError(
                    "Raw 311 SHA256 differs from frozen H3 v1 provenance:\n"
                    f"  expected={raw_311_expected_sha}\n"
                    f"  actual  ={raw_311_actual_sha}"
                )
            print("[PASS] raw 311 SHA256 matches frozen H3 v1 provenance")

        assigned = load_assigned_requests(assigned_path)
        print(f"[INFO] loaded {len(assigned):,} assigned H3 requests")

        reconstruction = verify_assigned_reconstructs_v1(
            assigned,
            node_index,
            graph_index,
            v1_targets,
            v1_mask,
        )
        print(
            "[PASS] assigned request table reconstructs frozen H3 v1 exactly; "
            f"observed sum={reconstruction['v1_observed_target_sum']:,}"
        )

        print("\n[4/8] Localizing Montréal timestamps and matching ERA5-Land t2m...")
        weathered, era5_provenance = add_weather_matches(
            assigned,
            era5_root,
            root,
        )
        print(
            f"[PASS] loaded/matched ERA5 data from "
            f"{len(era5_provenance)} monthly ARCO files"
        )

        print("\n[5/8] Applying H3 v2 weather-conditioning policy...")
        adjudicated = apply_v2_retention_policy(weathered)
        weather_coverage = assert_weather_coverage(adjudicated)

        full = adjudicated["month"] <= LAST_FULLY_OBSERVED_MONTH
        print(
            f"[INFO] v1 fully-observed request rows: "
            f"{int(full.sum()):,}"
        )
        print(
            f"[INFO] v2 retained fully-observed rows: "
            f"{int((adjudicated['retained_v2'] & full).sum()):,}"
        )
        print(
            f"[INFO] fully-observed DST-ambiguous slippery rows: "
            f"{weather_coverage['fully_observed_dst_ambiguous_slippery_requests']:,}"
        )
        print(
            f"[INFO] fully-observed DST-nonexistent slippery rows: "
            f"{weather_coverage['fully_observed_dst_nonexistent_slippery_requests']:,}"
        )

        print("\n[6/8] Building 53 x 484 x 1 candidate tensor...")
        targets, mask = build_candidate_tensor(
            adjudicated,
            node_index,
            graph_index,
            v1_mask,
        )
        if not np.array_equal(mask, v1_mask):
            raise BuildError("Candidate target mask differs from frozen H3 v1 mask.")
        print(
            f"[PASS] candidate tensor built; observed sum="
            f"{int(targets[mask].sum()):,}"
        )

        print("\n[7/8] Writing staged candidate and forensic artifacts...")
        tmp_forensic = safe_make_temp_dir(forensic_out)
        tmp_candidate = safe_make_temp_dir(candidate_out)

        write_candidate_outputs(
            tmp_candidate=tmp_candidate,
            tmp_forensic=tmp_forensic,
            root=root,
            assigned_path=assigned_path,
            raw_311=raw_311,
            era5_provenance=era5_provenance,
            df=adjudicated,
            node_index=node_index,
            graph_index=graph_index,
            targets=targets,
            mask=mask,
            v1_reconstruction=reconstruction,
            weather_coverage=weather_coverage,
            v1_dir=v1_dir,
            raw_311_expected_sha=raw_311_expected_sha,
            raw_311_actual_sha=raw_311_actual_sha,
        )
        print("[PASS] staged outputs written")

        print("\n[8/8] Re-verifying H3 v1 immutability and publishing outputs...")
        v1_hashes_after = verify_sha256_manifest(v1_dir)
        if v1_hashes_before != v1_hashes_after:
            raise BuildError("Frozen H3 v1 changed during candidate build.")
        print("[PASS] frozen H3 v1 remains byte-identical")

        # Both final destinations were checked before build; publish only now.
        atomic_publish(tmp_forensic, forensic_out)
        tmp_forensic = None
        atomic_publish(tmp_candidate, candidate_out)
        tmp_candidate = None

        print("\n" + "=" * 72)
        print("PASS — H3 v2 CANDIDATE BUILT; NOT YET FROZEN")
        print("=" * 72)
        print(f"Forensic outputs:\n  {forensic_out}")
        print(f"Candidate target:\n  {candidate_out}")
        print()
        print(
            "Next scientific gate: "
            "07_audit_h3_weather_conditioned_candidate_v2.py"
        )
        return 0

    except Exception as exc:
        print("\n" + "=" * 72, file=sys.stderr)
        print("BUILD FAILED — NOTHING EXISTING WAS OVERWRITTEN", file=sys.stderr)
        print("=" * 72, file=sys.stderr)
        print(str(exc), file=sys.stderr)

        for tmp in (tmp_forensic, tmp_candidate):
            if tmp is not None and tmp.exists():
                shutil.rmtree(tmp, ignore_errors=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
