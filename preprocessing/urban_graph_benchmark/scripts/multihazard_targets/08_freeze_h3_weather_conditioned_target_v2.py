#!/usr/bin/env python3
"""
Freeze the independently audited H3 weather-conditioned Montréal 311 target v2.

This script performs a release operation only. It does NOT recompute H3.

Preconditions
-------------
- Frozen H3 v1 passes its SHA256SUMS manifest.
- Candidate directory exists:
    data/ville_ai_unified_484_v0_ugnnv2/
      multihazard_targets/H3_weather_conditioned_311_candidate_v2
- Independent audit exists and reports PASS:
    transformation/winter311_484_audit/
      h3_weather_conditioned_v2_audit/audit_summary.json
- Candidate target is exactly 53 x 484 x 1 float32.
- Candidate target mask is exactly equal to H3 v1.
- Observed H3 v2 target sum is exactly 63,172.
- H3 v1 observed target sum is exactly 66,481.
- Independent audit reports exact candidate reconstruction and exact ERA5
  recomputation agreement.

Release semantics
-----------------
The frozen target preserves the candidate files byte-for-byte. No candidate
file is edited in-place. Release-only metadata are added beside them:

- RELEASE.md
- release_contract.json
- freeze_manifest.json
- SHA256SUMS

This intentionally keeps the original candidate `target_contract.json`
unchanged as provenance of what was audited.

Expected repository location
----------------------------
urban_graph_benchmark/scripts/multihazard_targets/
    08_freeze_h3_weather_conditioned_target_v2.py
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


SCRIPT_VERSION = "1.0.2"

BASE_REL = Path("data/ville_ai_unified_484_v0_ugnnv2")

V1_DIR_REL = (
    BASE_REL
    / "multihazard_targets/H3_winter_311_v1"
)

CANDIDATE_DIR_REL = (
    BASE_REL
    / "multihazard_targets/H3_weather_conditioned_311_candidate_v2"
)

AUDIT_DIR_REL = Path(
    "transformation/winter311_484_audit/h3_weather_conditioned_v2_audit"
)

FROZEN_DIR_REL = (
    BASE_REL
    / "multihazard_targets/H3_weather_conditioned_311_v2"
)

EXPECTED_SHAPE = (53, 484, 1)
EXPECTED_V1_OBSERVED_SUM = 66_481
EXPECTED_V2_OBSERVED_SUM = 63_172
EXPECTED_REMOVED = 3_309
EXPECTED_SLIPPERY_OBSERVED = 19_776
EXPECTED_SLIPPERY_RETAINED = 16_467

REQUIRED_CANDIDATE_FILES = (
    "targets.npy",
    "target_mask.npy",
    "node_index.parquet",
    "graph_sample_index.parquet",
    "target_contract.json",
    "source_provenance.json",
    "audit.json",
    "candidate_output_sha256.json",
)

REQUIRED_AUDIT_FILES = (
    "audit_summary.json",
    "audit_report.md",
    "threshold_sensitivity.csv",
    "v1_v2_category_comparison.csv",
    "v1_v2_monthly_comparison.csv",
    "near_threshold_cases.csv",
    "era5_exact_t2m_recompute_comparison.parquet",
    "derived_output_sha256.json",
)


class FreezeError(RuntimeError):
    pass


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Freeze independently audited H3 weather-conditioned target v2."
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
        help=f"Frozen output directory. Default: {FROZEN_DIR_REL}",
    )
    return parser.parse_args()


def detect_root(explicit: Path | None) -> Path:
    if explicit is not None:
        root = explicit.expanduser().resolve()
        if not (root / "urban_graph_benchmark").exists():
            raise FreezeError(f"Invalid --root: {root}")
        return root

    here = Path(__file__).resolve()
    candidates = [here.parents[3], Path.cwd().resolve()]
    for candidate in candidates:
        if (
            (candidate / "urban_graph_benchmark").exists()
            and (candidate / BASE_REL).exists()
        ):
            return candidate
    raise FreezeError(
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
        raise FreezeError(f"Missing SHA256SUMS: {manifest}")

    verified: dict[str, str] = {}

    for raw_line in manifest.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue

        try:
            expected, rel = line.split(maxsplit=1)
        except ValueError as exc:
            raise FreezeError(
                f"Malformed SHA256SUMS line: {raw_line!r}"
            ) from exc

        rel = rel.lstrip("* ").strip()
        path = directory / rel

        if not path.exists():
            raise FreezeError(
                f"SHA256SUMS references missing file: {path}"
            )

        actual = sha256_file(path)
        if actual != expected:
            raise FreezeError(
                f"SHA256 mismatch:\n"
                f"  {path}\n"
                f"  expected={expected}\n"
                f"  actual  ={actual}"
            )

        verified[rel] = actual

    return verified



def atomic_publish(tmp_dir: Path, final_dir: Path) -> None:
    """
    Atomically publish the staged frozen release.

    Both directories live under the same parent filesystem, so os.replace()
    performs a single atomic rename. Refuse to overwrite an existing release.
    """
    if not tmp_dir.exists():
        raise FreezeError(
            f"Staged release directory is missing:\n  {tmp_dir}"
        )

    if final_dir.exists():
        raise FreezeError(
            f"Refusing to overwrite existing frozen release:\n  {final_dir}"
        )

    os.replace(tmp_dir, final_dir)


def verify_candidate_internal_fingerprints(candidate_dir: Path) -> dict[str, str]:
    p = candidate_dir / "candidate_output_sha256.json"
    if not p.exists():
        raise FreezeError(f"Missing candidate fingerprints: {p}")

    fingerprints = json_load(p)
    if not isinstance(fingerprints, dict):
        raise FreezeError(
            "candidate_output_sha256.json is not a JSON object."
        )

    verified: dict[str, str] = {}

    for rel, expected in sorted(fingerprints.items()):
        path = candidate_dir / rel
        if not path.exists():
            raise FreezeError(
                f"Candidate fingerprint references missing file: {path}"
            )

        actual = sha256_file(path)
        if actual != expected:
            raise FreezeError(
                f"Candidate file changed after build:\n"
                f"  {path}\n"
                f"  expected={expected}\n"
                f"  actual  ={actual}"
            )

        verified[rel] = actual

    return verified


def verify_audit_internal_fingerprints(audit_dir: Path) -> dict[str, str]:
    p = audit_dir / "derived_output_sha256.json"
    if not p.exists():
        raise FreezeError(f"Missing audit fingerprints: {p}")

    fingerprints = json_load(p)
    if not isinstance(fingerprints, dict):
        raise FreezeError(
            "derived_output_sha256.json is not a JSON object."
        )

    verified: dict[str, str] = {}

    for rel, expected in sorted(fingerprints.items()):
        path = audit_dir / rel
        if not path.exists():
            raise FreezeError(
                f"Audit fingerprint references missing file: {path}"
            )

        actual = sha256_file(path)
        if actual != expected:
            raise FreezeError(
                f"Audit file changed after audit:\n"
                f"  {path}\n"
                f"  expected={expected}\n"
                f"  actual  ={actual}"
            )

        verified[rel] = actual

    return verified


def verify_required_files(directory: Path, names: tuple[str, ...], label: str) -> None:
    missing = [name for name in names if not (directory / name).exists()]
    if missing:
        raise FreezeError(
            f"{label} is missing required files: {missing}"
        )


def verify_candidate_contract(
    v1_dir: Path,
    candidate_dir: Path,
) -> dict[str, Any]:
    v1_targets = np.load(
        v1_dir / "targets.npy",
        allow_pickle=False,
    )
    v1_mask = np.load(
        v1_dir / "target_mask.npy",
        allow_pickle=False,
    )

    v2_targets = np.load(
        candidate_dir / "targets.npy",
        allow_pickle=False,
    )
    v2_mask = np.load(
        candidate_dir / "target_mask.npy",
        allow_pickle=False,
    )

    if v1_targets.shape != EXPECTED_SHAPE:
        raise FreezeError(
            f"H3 v1 shape {v1_targets.shape} != {EXPECTED_SHAPE}"
        )
    if v2_targets.shape != EXPECTED_SHAPE:
        raise FreezeError(
            f"H3 v2 shape {v2_targets.shape} != {EXPECTED_SHAPE}"
        )
    if v1_mask.shape != EXPECTED_SHAPE:
        raise FreezeError(
            f"H3 v1 mask shape {v1_mask.shape} != {EXPECTED_SHAPE}"
        )
    if v2_mask.shape != EXPECTED_SHAPE:
        raise FreezeError(
            f"H3 v2 mask shape {v2_mask.shape} != {EXPECTED_SHAPE}"
        )

    if v2_targets.dtype != np.float32:
        raise FreezeError(
            f"H3 v2 target dtype is {v2_targets.dtype}, expected float32"
        )
    if v2_mask.dtype != np.bool_:
        raise FreezeError(
            f"H3 v2 mask dtype is {v2_mask.dtype}, expected bool"
        )

    if not np.array_equal(v2_mask, v1_mask):
        raise FreezeError(
            "H3 v2 target mask differs from frozen H3 v1 mask."
        )

    if not np.isfinite(v2_targets[v2_mask]).all():
        raise FreezeError(
            "H3 v2 contains non-finite values where mask=True."
        )
    if not np.isnan(v2_targets[~v2_mask]).all():
        raise FreezeError(
            "H3 v2 masked cells are not all NaN."
        )

    v1_nodes = pd.read_parquet(v1_dir / "node_index.parquet")
    v2_nodes = pd.read_parquet(candidate_dir / "node_index.parquet")
    if not v1_nodes.equals(v2_nodes):
        raise FreezeError(
            "H3 v2 node_index differs from frozen H3 v1."
        )

    v1_graph = pd.read_parquet(v1_dir / "graph_sample_index.parquet")
    v2_graph = pd.read_parquet(
        candidate_dir / "graph_sample_index.parquet"
    )
    if not v1_graph.equals(v2_graph):
        raise FreezeError(
            "H3 v2 graph_sample_index differs from frozen H3 v1."
        )

    v1_sum = int(v1_targets[v1_mask].sum())
    v2_sum = int(v2_targets[v2_mask].sum())

    if v1_sum != EXPECTED_V1_OBSERVED_SUM:
        raise FreezeError(
            f"H3 v1 observed sum changed: {v1_sum} != "
            f"{EXPECTED_V1_OBSERVED_SUM}"
        )
    if v2_sum != EXPECTED_V2_OBSERVED_SUM:
        raise FreezeError(
            f"H3 v2 observed sum unexpected: {v2_sum} != "
            f"{EXPECTED_V2_OBSERVED_SUM}"
        )
    if v1_sum - v2_sum != EXPECTED_REMOVED:
        raise FreezeError(
            f"H3 v2 removal count unexpected: {v1_sum - v2_sum} != "
            f"{EXPECTED_REMOVED}"
        )

    false_by_graph = (~v2_mask[:, :, 0]).sum(axis=1)
    if false_by_graph[:-1].sum() != 0:
        raise FreezeError(
            "A pre-May-2026 target cell is unexpectedly masked."
        )
    if int(false_by_graph[-1]) != 484:
        raise FreezeError(
            "May-2026 is not exactly fully masked."
        )

    return {
        "shape": list(v2_targets.shape),
        "target_dtype": str(v2_targets.dtype),
        "mask_dtype": str(v2_mask.dtype),
        "v1_observed_sum": v1_sum,
        "v2_observed_sum": v2_sum,
        "removed_from_v1": v1_sum - v2_sum,
        "mask_exactly_equals_v1": True,
        "axes_exactly_equal_v1": True,
        "may_2026_fully_masked": True,
    }


def verify_independent_audit(audit_dir: Path) -> dict[str, Any]:
    summary_path = audit_dir / "audit_summary.json"
    summary = json_load(summary_path)

    if summary.get("status") != "PASS":
        raise FreezeError(
            f"Independent audit status is not PASS: "
            f"{summary.get('status')!r}"
        )

    candidate = summary.get("candidate", {})
    era5 = summary.get("era5", {})
    retention = summary.get("retention", {})
    timezone_info = summary.get("timezone", {})
    request_cohort = summary.get("request_cohort", {})

    checks = {
        "candidate exact observed cell match": (
            candidate.get("exact_observed_cell_match") is True
        ),
        "candidate observed sum": (
            int(candidate.get("observed_target_sum", -1))
            == EXPECTED_V2_OBSERVED_SUM
        ),
        "candidate removed from v1": (
            int(candidate.get("removed_from_v1", -1))
            == EXPECTED_REMOVED
        ),
        "mask equals v1": (
            candidate.get("mask_exactly_equals_v1") is True
        ),
        "May 2026 fully masked": (
            candidate.get("may_2026_fully_masked") is True
        ),
        "ERA5 exact recomputation pass": (
            era5.get("exact_temperature_recomputation_pass") is True
        ),
        "ERA5 missing exact t2m": (
            int(era5.get("missing_exact_t2m", -1)) == 0
        ),
        "ERA5 rows over tolerance": (
            int(era5.get("rows_over_tolerance", -1)) == 0
        ),
        "request cohort exact match": (
            request_cohort.get("exact_request_cohort_match") is True
        ),
        "DST ambiguous observed slippery": (
            int(
                timezone_info.get(
                    "dst_ambiguous_observed_slippery",
                    -1,
                )
            )
            == 0
        ),
        "DST nonexistent observed slippery": (
            int(
                timezone_info.get(
                    "dst_nonexistent_observed_slippery",
                    -1,
                )
            )
            == 0
        ),
        "slippery observed": (
            int(retention.get("slippery_observed", -1))
            == EXPECTED_SLIPPERY_OBSERVED
        ),
        "slippery retained exact <0C": (
            int(
                retention.get(
                    "slippery_retained_exact_lt_0C",
                    -1,
                )
            )
            == EXPECTED_SLIPPERY_RETAINED
        ),
    }

    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise FreezeError(
            "Independent audit preconditions failed:\n  - "
            + "\n  - ".join(failed)
        )

    max_diff = float(era5.get("max_abs_difference_C", float("nan")))
    if not np.isfinite(max_diff) or max_diff != 0.0:
        raise FreezeError(
            f"Expected exact builder-vs-audit temperature agreement, "
            f"got max_abs_difference_C={max_diff}"
        )

    return summary


def verify_candidate_audit_json(candidate_dir: Path) -> dict[str, Any]:
    audit = json_load(candidate_dir / "audit.json")

    if audit.get("builder_status") != "PASS_BUILT_PENDING_INDEPENDENT_AUDIT_07":
        raise FreezeError(
            "Candidate audit.json builder_status is unexpected: "
            f"{audit.get('builder_status')!r}"
        )

    candidate = audit.get("candidate", {})
    if int(candidate.get("observed_target_sum", -1)) != EXPECTED_V2_OBSERVED_SUM:
        raise FreezeError(
            "Candidate audit.json observed target sum does not equal 63,172."
        )
    if candidate.get("mask_exactly_equals_h3_v1") is not True:
        raise FreezeError(
            "Candidate audit.json does not report exact H3-v1 mask reuse."
        )

    return audit


def snapshot_candidate_files(candidate_dir: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for path in sorted(candidate_dir.rglob("*")):
        if path.is_file():
            result[str(path.relative_to(candidate_dir))] = sha256_file(path)
    return result



def safe_make_temp_dir(final_dir: Path) -> Path:
    """
    Create a staging directory beside the intended frozen output.

    Refuses to proceed if the final frozen directory already exists, so a
    failed or repeated freeze can never silently overwrite an existing release.
    """
    final_dir.parent.mkdir(parents=True, exist_ok=True)

    if final_dir.exists():
        raise FreezeError(
            f"Refusing to overwrite existing frozen release:\n  {final_dir}"
        )

    return Path(
        tempfile.mkdtemp(
            prefix=f".{final_dir.name}.tmp.",
            dir=str(final_dir.parent),
        )
    )


def copy_candidate_byte_for_byte(
    candidate_dir: Path,
    tmp_release: Path,
) -> None:
    tmp_release.mkdir(parents=True, exist_ok=True)

    for source in sorted(candidate_dir.rglob("*")):
        rel = source.relative_to(candidate_dir)
        dest = tmp_release / rel

        if source.is_dir():
            dest.mkdir(parents=True, exist_ok=True)
        elif source.is_file():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)


def verify_copy_exact(
    candidate_snapshot: dict[str, str],
    tmp_release: Path,
) -> None:
    for rel, expected_sha in candidate_snapshot.items():
        path = tmp_release / rel
        if not path.exists():
            raise FreezeError(
                f"Frozen staging copy is missing candidate file: {rel}"
            )

        actual_sha = sha256_file(path)
        if actual_sha != expected_sha:
            raise FreezeError(
                f"Candidate file changed during freeze copy:\n"
                f"  {rel}\n"
                f"  expected={expected_sha}\n"
                f"  actual  ={actual_sha}"
            )


def build_release_contract(
    root: Path,
    candidate_dir: Path,
    audit_dir: Path,
    candidate_contract: dict[str, Any],
    audit_summary: dict[str, Any],
    tensor_check: dict[str, Any],
) -> dict[str, Any]:
    return {
        "artifact_id": "H3_weather_conditioned_311_v2",
        "release_status": "FROZEN",
        "release_version": "2.0",
        "hazard_id": "winter_snow_ice",
        "release_semantics": (
            "Monthly Montréal 311 winter-surface burden. "
            "Opération déneigement is retained directly. "
            "Trottoir glissant and Chaussée glissante are retained iff "
            "independently matched ERA5-Land 2 m air temperature at exact "
            "request time is strictly below 0 degrees C."
        ),
        "primary_threshold": {
            "variable": "ERA5-Land 2m_temperature",
            "working_units": "degrees_C",
            "operator": "<",
            "threshold": 0.0,
            "time_reference": "exact 311 request timestamp",
        },
        "timezone": {
            "311_interpretation": "America/Toronto civil time",
            "era5_basis": "UTC",
            "conversion": "America/Toronto -> UTC",
            "observed_dst_ambiguous_slippery_requests": 0,
            "observed_dst_nonexistent_slippery_requests": 0,
        },
        "sensitivity_note": {
            "previous_3h_and_6h_windows_are_primary_target": False,
            "prior_3h_freezing_among_exact_rule_rejections": int(
                audit_summary["sensitivity"][
                    "exact_rejected_but_previous_3h_freezing"
                ]
            ),
            "prior_6h_freezing_among_exact_rule_rejections": int(
                audit_summary["sensitivity"][
                    "exact_rejected_but_previous_6h_freezing"
                ]
            ),
            "interpretation": (
                "The 3h/6h diagnostics are materially different ontologies "
                "and are preserved as sensitivity only."
            ),
        },
        "tensor": tensor_check,
        "provenance": {
            "candidate_directory": relpath(candidate_dir, root),
            "independent_audit_directory": relpath(audit_dir, root),
            "candidate_target_contract_artifact_id": (
                candidate_contract.get("artifact_id")
            ),
            "independent_audit_status": audit_summary.get("status"),
        },
        "immutability": {
            "candidate_files_copied_byte_for_byte": True,
            "frozen_h3_v1_modified": False,
        },
    }


def write_release_md(
    path: Path,
    release_contract: dict[str, Any],
    audit_summary: dict[str, Any],
) -> None:
    s = audit_summary["sensitivity"]

    text = f"""# H3 weather-conditioned Montréal 311 target v2

**Release status:** FROZEN  
**Release version:** 2.0  
**Observed target sum:** {EXPECTED_V2_OBSERVED_SUM:,}  
**Frozen H3 v1 observed target sum:** {EXPECTED_V1_OBSERVED_SUM:,}  
**Requests removed relative to v1:** {EXPECTED_REMOVED:,}

## Definition

The H3-v2 monthly target preserves the H3-v1 Montréal 311 request cohort,
canonical 484-tract axis, 53-month graph axis, spatial assignment semantics,
and target mask.

The semantic change is restricted to slippery-surface requests:

- `Opération déneigement` is retained directly.
- `Trottoir glissant` is retained only when exact request-time ERA5-Land
  2 m air temperature is strictly `< 0 °C`.
- `Chaussée glissante` is retained only when exact request-time ERA5-Land
  2 m air temperature is strictly `< 0 °C`.

`DDS_DATE_CREATION` / the frozen assigned-request `date` field is interpreted
as Montréal civil time (`America/Toronto`) and converted to UTC before the
ERA5-Land match.

## Independent audit

The independent audit passed all release gates:

- 66,489-request forensic cohort exactly matched the frozen-v1 assigned cohort.
- 19,776 observed slippery-request temperatures were independently recomputed
  directly from raw hourly ERA5-Land ARCO data.
- Maximum builder-vs-audit exact-temperature difference: 0 °C.
- Candidate retention decisions exactly matched the independent audit.
- The independently reconstructed 53 × 484 × 1 target exactly matched the
  candidate tensor.
- Frozen H3 v1 remained byte-identical.
- No observed slippery request fell in a DST ambiguous or nonexistent local
  timestamp.

## Sensitivity

The primary target remains the exact-request-time `< 0 °C` ontology.

Among exact-rule rejections:

- {int(s["exact_rejected_but_previous_3h_freezing"]):,} had freezing within
  the preceding 3 hours.
- {int(s["exact_rejected_but_previous_6h_freezing"]):,} had freezing within
  the preceding 6 hours.

These are **diagnostics only**. H3 v2 must not be described as a generic
"recent freezing conditions" target.

## Masking

May 2026 remains fully masked, exactly as in frozen H3 v1.

## Release construction

All candidate artifact files were copied byte-for-byte into this frozen release.
Release-only metadata were then added. The original candidate
`target_contract.json` is intentionally retained unchanged as provenance of
the independently audited candidate.
"""
    path.write_text(text, encoding="utf-8")


def write_freeze_manifest(
    path: Path,
    root: Path,
    candidate_dir: Path,
    audit_dir: Path,
    release_dir: Path,
    candidate_snapshot: dict[str, str],
    audit_summary: dict[str, Any],
) -> None:
    manifest = {
        "artifact_id": "H3_weather_conditioned_311_v2",
        "release_status": "FROZEN",
        "release_version": "2.0",
        "freeze_script_version": SCRIPT_VERSION,
        "freeze_script_path": relpath(Path(__file__), root),
        "freeze_script_sha256": sha256_file(Path(__file__).resolve()),
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_candidate": relpath(candidate_dir, root),
        "independent_audit": relpath(audit_dir, root),
        "frozen_output": relpath(release_dir, root),
        "candidate_files_copied_byte_for_byte": True,
        "candidate_file_sha256": candidate_snapshot,
        "release_gates": {
            "independent_audit_status": audit_summary.get("status"),
            "candidate_exact_observed_cell_match": audit_summary[
                "candidate"
            ].get("exact_observed_cell_match"),
            "era5_exact_temperature_recomputation_pass": audit_summary[
                "era5"
            ].get("exact_temperature_recomputation_pass"),
            "era5_max_abs_temperature_difference_C": audit_summary[
                "era5"
            ].get("max_abs_difference_C"),
            "observed_target_sum": EXPECTED_V2_OBSERVED_SUM,
            "removed_from_v1": EXPECTED_REMOVED,
        },
    }
    json_dump(path, manifest)


def write_sha256sums(directory: Path) -> None:
    entries: list[tuple[str, str]] = []

    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel = str(path.relative_to(directory))
        if rel == "SHA256SUMS":
            continue
        entries.append((sha256_file(path), rel))

    content = "".join(
        f"{digest}  {rel}\n"
        for digest, rel in entries
    )
    (directory / "SHA256SUMS").write_text(
        content,
        encoding="utf-8",
    )


def verify_final_release(
    release_dir: Path,
    candidate_snapshot: dict[str, str],
) -> dict[str, Any]:
    verify_copy_exact(candidate_snapshot, release_dir)

    manifest_hashes = verify_sha256_manifest(release_dir)

    targets = np.load(
        release_dir / "targets.npy",
        allow_pickle=False,
    )
    mask = np.load(
        release_dir / "target_mask.npy",
        allow_pickle=False,
    )

    observed_sum = int(targets[mask].sum())

    if observed_sum != EXPECTED_V2_OBSERVED_SUM:
        raise FreezeError(
            f"Frozen release observed sum is {observed_sum}, expected "
            f"{EXPECTED_V2_OBSERVED_SUM}."
        )

    return {
        "sha256_manifest_file_count": len(manifest_hashes),
        "observed_target_sum": observed_sum,
        "candidate_files_still_byte_identical": True,
    }


def main() -> int:
    args = parse_args()
    root = detect_root(args.root)

    v1_dir = root / V1_DIR_REL
    candidate_dir = root / CANDIDATE_DIR_REL
    audit_dir = root / AUDIT_DIR_REL
    frozen_dir = resolve_under_root(
        root,
        args.output,
        FROZEN_DIR_REL,
    )

    print("=" * 76)
    print("H3 WEATHER-CONDITIONED 311 TARGET v2 — FREEZE")
    print("=" * 76)
    print(f"root:      {root}")
    print(f"H3 v1:    {v1_dir}")
    print(f"candidate: {candidate_dir}")
    print(f"audit:     {audit_dir}")
    print(f"frozen:    {frozen_dir}")

    tmp_release: Path | None = None

    try:
        print("\n[1/8] Verifying frozen H3 v1...")
        v1_hashes_before = verify_sha256_manifest(v1_dir)
        print(
            f"[PASS] verified {len(v1_hashes_before)} frozen H3 v1 files"
        )

        print("\n[2/8] Verifying candidate artifacts and fingerprints...")
        verify_required_files(
            candidate_dir,
            REQUIRED_CANDIDATE_FILES,
            "H3 v2 candidate",
        )
        candidate_fingerprints = verify_candidate_internal_fingerprints(
            candidate_dir
        )
        candidate_snapshot = snapshot_candidate_files(candidate_dir)
        print(
            f"[PASS] verified candidate fingerprints; "
            f"{len(candidate_snapshot)} candidate files snapshotted"
        )

        print("\n[3/8] Verifying independent audit artifacts...")
        verify_required_files(
            audit_dir,
            REQUIRED_AUDIT_FILES,
            "H3 v2 independent audit",
        )
        audit_fingerprints = verify_audit_internal_fingerprints(
            audit_dir
        )
        audit_summary = verify_independent_audit(audit_dir)
        print(
            f"[PASS] independent audit status=PASS; "
            f"verified {len(audit_fingerprints)} audit fingerprints"
        )

        print("\n[4/8] Re-validating candidate tensor contract...")
        tensor_check = verify_candidate_contract(
            v1_dir,
            candidate_dir,
        )
        candidate_audit = verify_candidate_audit_json(candidate_dir)
        print(
            f"[PASS] candidate target sum="
            f"{tensor_check['v2_observed_sum']:,}; "
            f"removed={tensor_check['removed_from_v1']:,}"
        )

        print("\n[5/8] Creating staged frozen release...")
        tmp_release = safe_make_temp_dir(frozen_dir)

        copy_candidate_byte_for_byte(
            candidate_dir,
            tmp_release,
        )
        verify_copy_exact(
            candidate_snapshot,
            tmp_release,
        )
        print("[PASS] candidate files copied byte-for-byte")

        candidate_contract = json_load(
            candidate_dir / "target_contract.json"
        )

        release_contract = build_release_contract(
            root=root,
            candidate_dir=candidate_dir,
            audit_dir=audit_dir,
            candidate_contract=candidate_contract,
            audit_summary=audit_summary,
            tensor_check=tensor_check,
        )

        json_dump(
            tmp_release / "release_contract.json",
            release_contract,
        )

        write_release_md(
            tmp_release / "RELEASE.md",
            release_contract,
            audit_summary,
        )

        write_freeze_manifest(
            path=tmp_release / "freeze_manifest.json",
            root=root,
            candidate_dir=candidate_dir,
            audit_dir=audit_dir,
            release_dir=frozen_dir,
            candidate_snapshot=candidate_snapshot,
            audit_summary=audit_summary,
        )

        print("[PASS] release-only metadata added")

        print("\n[6/8] Writing frozen SHA256SUMS...")
        write_sha256sums(tmp_release)
        staged_check = verify_final_release(
            tmp_release,
            candidate_snapshot,
        )
        print(
            f"[PASS] staged SHA256SUMS verifies "
            f"{staged_check['sha256_manifest_file_count']} files"
        )

        print("\n[7/8] Re-verifying H3 v1 and source candidate immutability...")
        v1_hashes_after = verify_sha256_manifest(v1_dir)
        if v1_hashes_before != v1_hashes_after:
            raise FreezeError(
                "Frozen H3 v1 changed during freeze operation."
            )

        candidate_snapshot_after = snapshot_candidate_files(candidate_dir)
        if candidate_snapshot != candidate_snapshot_after:
            raise FreezeError(
                "H3 v2 candidate changed during freeze operation."
            )

        verify_candidate_internal_fingerprints(candidate_dir)
        print("[PASS] H3 v1 and source candidate remain byte-identical")

        print("\n[8/8] Publishing frozen release atomically...")
        atomic_publish(tmp_release, frozen_dir)
        tmp_release = None

        final_check = verify_final_release(
            frozen_dir,
            candidate_snapshot,
        )
        print("[PASS] frozen release published and re-verified")

        print("\n" + "=" * 76)
        print("PASS — H3 v2 FROZEN")
        print("=" * 76)
        print(f"Frozen release:\n  {frozen_dir}")
        print()
        print(
            f"Observed target sum: "
            f"{final_check['observed_target_sum']:,}"
        )
        print(
            f"SHA256-covered release files: "
            f"{final_check['sha256_manifest_file_count']}"
        )
        print()
        print(
            "Next pipeline step: "
            "09_build_h3_weather_conditioned_history_v2.py"
        )
        return 0

    except Exception as exc:
        print("\n" + "=" * 76, file=sys.stderr)
        print(
            "FREEZE FAILED — NO EXISTING ARTIFACT WAS MODIFIED",
            file=sys.stderr,
        )
        print("=" * 76, file=sys.stderr)
        print(str(exc), file=sys.stderr)

        if tmp_release is not None and tmp_release.exists():
            shutil.rmtree(
                tmp_release,
                ignore_errors=True,
            )

        return 1


if __name__ == "__main__":
    raise SystemExit(main())
