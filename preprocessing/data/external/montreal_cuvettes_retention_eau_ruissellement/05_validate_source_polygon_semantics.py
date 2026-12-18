"""
Validate the semantic meaning of one source polygon in the Montréal 2021
runoff-retention cuvette dataset.

This stage does not modify geometry and does not create training features.
It freezes a reproducible semantic contract using:

1. the official Ville de Montréal methodology statement;
2. the local Esri lineage metadata;
3. the validated Stage 2 preparation audit; and
4. the validated Stage 4 reconstruction audit.

Output
------
data/external/montreal_cuvettes_retention_eau_ruissellement/output/
    source_polygon_semantics_audit.json
"""

from __future__ import annotations

import hashlib
import html
import json
import os
import platform
import re
import sys
from pathlib import Path
from typing import Any


SCRIPT_VERSION = "1.0"

OFFICIAL_DATASET_URL = (
    "https://donnees.montreal.ca/dataset/"
    "cuvettes-retention-eau-ruissellement"
)
OFFICIAL_DOCUMENTATION_RETRIEVED_DATE = "2026-07-03"

# Frozen from the official Ville de Montréal dataset methodology.
OFFICIAL_POLYGON_SEMANTICS_FR = (
    "Polygones représentant les cuvettes de rétention d’eau de "
    "ruissellement à une résolution de un mètre."
)
OFFICIAL_DEPTH_SEMANTICS_FR = (
    "Les hauteurs de cuvettes spécifiées (0-50 mm, 50-100 mm, "
    "100-300 mm ou supérieur à 300 mm) représentent la hauteur "
    "d'eau maximum pour remplir la cuvette."
)
OFFICIAL_MODEL_LIMITATION_FR = (
    "La carte ne prend pas en considération le système d'égouts, "
    "présume une saturation totale et considère une pluie infinie."
)

EXPECTED_PREPARED_PATCH_COUNT = 410_694
EXPECTED_DEPTH_CLASSES = {
    "0_50_mm",
    "50_100_mm",
    "100_300_mm",
    "gt_300_mm",
}

SCRIPT_PATH = Path(__file__).resolve()
DATASET_ROOT = SCRIPT_PATH.parent
OUTPUT_DIR = DATASET_ROOT / "output"

RAW_XML_PATH = (
    DATASET_ROOT
    / "raw"
    / "cuvettes-retention-eau-ruissellement-2021"
    / "cuvettes-retention-eau-ruissellement-2021.xml"
)
PREPARATION_AUDIT_PATH = (
    OUTPUT_DIR / "cuvettes_2021_preparation_audit.json"
)
RECONSTRUCTION_AUDIT_PATH = (
    OUTPUT_DIR / "physical_cuvette_reconstruction_audit.json"
)

OUTPUT_AUDIT_PATH = (
    OUTPUT_DIR / "source_polygon_semantics_audit.json"
)
TEMP_OUTPUT_AUDIT_PATH = (
    OUTPUT_DIR / ".source_polygon_semantics_audit.json.tmp"
)


class SemanticAuditError(RuntimeError):
    """Raised when the source-polygon semantic contract cannot be validated."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required file not found: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(data, dict):
        raise SemanticAuditError(
            f"Expected a JSON object in {path}, observed {type(data).__name__}."
        )

    return data


def require_equal(label: str, observed: Any, expected: Any) -> None:
    if observed != expected:
        raise SemanticAuditError(
            f"{label} mismatch: expected {expected!r}, observed {observed!r}."
        )


def require_true(label: str, condition: bool) -> None:
    if not condition:
        raise SemanticAuditError(f"Required validation failed: {label}.")


def find_marker(text: str, pattern: str) -> bool:
    return re.search(pattern, text, flags=re.IGNORECASE | re.DOTALL) is not None


def atomic_write_json(path: Path, temporary_path: Path, payload: dict[str, Any]) -> None:
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if TEMP_OUTPUT_AUDIT_PATH.exists():
        TEMP_OUTPUT_AUDIT_PATH.unlink()

    if not RAW_XML_PATH.exists():
        raise FileNotFoundError(f"Required source metadata not found: {RAW_XML_PATH}")

    preparation_audit = load_json(PREPARATION_AUDIT_PATH)
    reconstruction_audit = load_json(RECONSTRUCTION_AUDIT_PATH)

    require_equal(
        "Stage 2 preparation status",
        preparation_audit.get("status"),
        "PASS",
    )
    require_equal(
        "Stage 4 reconstruction status",
        reconstruction_audit.get("status"),
        "PASS",
    )

    preparation = preparation_audit.get("preparation", {})
    reconstruction = reconstruction_audit.get("reconstruction", {})
    connectivity = reconstruction_audit.get("connectivity", {})
    validation = reconstruction_audit.get("validation", {})

    require_equal(
        "prepared output row count",
        preparation.get("output_row_count"),
        EXPECTED_PREPARED_PATCH_COUNT,
    )
    require_equal(
        "patch membership row count",
        reconstruction.get("patch_membership_row_count"),
        EXPECTED_PREPARED_PATCH_COUNT,
    )

    observed_classes = set(
        preparation.get("prepared_class_counts", {}).keys()
    )
    require_equal(
        "prepared depth classes",
        observed_classes,
        EXPECTED_DEPTH_CLASSES,
    )

    require_true(
        "all prepared patches assigned exactly once",
        bool(validation.get("all_prepared_patches_assigned_exactly_once")),
    )
    require_true(
        "all reconstructed geometries valid",
        bool(validation.get("all_physical_geometries_valid")),
    )

    multi_patch_count = int(
        reconstruction.get("multi_patch_physical_cuvette_count", -1)
    )
    multi_borough_count = int(
        reconstruction.get("multi_borough_physical_cuvette_count", -1)
    )
    mixed_depth_count = int(
        reconstruction.get("mixed_depth_class_physical_cuvette_count", -1)
    )
    same_class_connected_pairs = int(
        connectivity.get("same_class_connected_pair_count", -1)
    )
    cross_class_connected_pairs = int(
        connectivity.get("cross_class_connected_pair_count", -1)
    )

    require_true(
        "multi-patch components exist",
        multi_patch_count > 0,
    )
    require_equal(
        "every multi-patch component is multi-borough",
        multi_borough_count,
        multi_patch_count,
    )
    require_equal(
        "mixed-depth reconstructed components",
        mixed_depth_count,
        0,
    )
    require_true(
        "same-class connected pairs exist",
        same_class_connected_pairs > 0,
    )
    require_equal(
        "cross-class connected pairs",
        cross_class_connected_pairs,
        0,
    )

    raw_xml = RAW_XML_PATH.read_text(
        encoding="utf-8",
        errors="replace",
    )
    decoded_xml = html.unescape(raw_xml)

    lineage_markers = {
        "raster_to_polygon_operation_present": find_marker(
            decoded_xml,
            r"RasterToPolygon",
        ),
        "maximum_depth_raster_or_polygon_name_present": find_marker(
            decoded_xml,
            r"(Int_MaxDepIn1|MaxDepthPolyg)",
        ),
        "numeric_depth_in_metres_created": find_marker(
            decoded_xml,
            r"Profon_metre",
        ),
        "numeric_depth_in_millimetres_created": find_marker(
            decoded_xml,
            r"Profon_mm",
        ),
        "depth_class_field_created": find_marker(
            decoded_xml,
            r"(field_name|CalculateField)[^<\n]*Classe",
        ),
        "all_four_class_labels_present": all(
            label in decoded_xml
            for label in (
                "0 à 50 mm",
                "50 à 100 mm",
                "100 à 300 mm",
                "&gt; 300 mm",
            )
        )
        or all(
            label in decoded_xml
            for label in (
                "0 à 50 mm",
                "50 à 100 mm",
                "100 à 300 mm",
                "> 300 mm",
            )
        ),
        "administrative_boundary_intersection_present": (
            find_marker(decoded_xml, r"\bIntersect\b")
            and find_marker(
                decoded_xml,
                r"limites-administratives-agglomeration",
            )
        ),
    }

    missing_lineage_markers = [
        name
        for name, present in lineage_markers.items()
        if not present
    ]

    require_equal(
        "missing required source-lineage markers",
        missing_lineage_markers,
        [],
    )

    conclusion = {
        "source_row_semantics": (
            "One source row represents one polygonal fragment of a mapped "
            "runoff-retention cuvette footprint. The cuvette is assigned one "
            "class according to the maximum water height required to fill it."
        ),
        "why_fragments_exist": (
            "The final source was intersected with Montréal agglomeration "
            "administrative boundaries. A single mapped cuvette can therefore "
            "appear as multiple same-class source rows where it crosses an "
            "administrative boundary."
        ),
        "stage4_semantics": (
            "Stage 4 reconnects those same-class administrative fragments "
            "into one mapped cuvette. It is not expected to merge different "
            "depth classes because the depth class describes the maximum fill "
            "height of the whole mapped cuvette."
        ),
        "approved_training_semantics": (
            "Counts derived from Stage 4 may be used as counts of mapped "
            "topographic cuvettes. They must not be described as observed "
            "flood events, sewer catchments, or hydraulically validated "
            "drainage basins."
        ),
        "preferred_final_prefix": "mapped_cuvette_",
        "deprecated_final_prefix": "physical_cuvette_",
        "reason_for_naming_change": (
            "The official source represents modelled topographic cuvettes. "
            "The word 'mapped' is more precise than 'physical' and avoids "
            "implying field verification or sewer-network modelling."
        ),
    }

    audit = {
        "report_schema_version": "1.0",
        "status": "PASS",
        "dataset": {
            "name": (
                "Montréal 2021 runoff-retention cuvette source-polygon "
                "semantic validation"
            ),
            "year": 2021,
        },
        "processor": {
            "file": SCRIPT_PATH.name,
            "version": SCRIPT_VERSION,
            "sha256": sha256_file(SCRIPT_PATH),
            "python_version": platform.python_version(),
        },
        "official_documentation": {
            "publisher": "Ville de Montréal",
            "dataset_url": OFFICIAL_DATASET_URL,
            "retrieved_date": OFFICIAL_DOCUMENTATION_RETRIEVED_DATE,
            "polygon_semantics_fr": OFFICIAL_POLYGON_SEMANTICS_FR,
            "depth_semantics_fr": OFFICIAL_DEPTH_SEMANTICS_FR,
            "model_limitation_fr": OFFICIAL_MODEL_LIMITATION_FR,
        },
        "local_lineage_evidence": {
            "path": str(RAW_XML_PATH),
            "sha256": sha256_file(RAW_XML_PATH),
            "markers": lineage_markers,
            "missing_required_markers": missing_lineage_markers,
        },
        "validated_stage_evidence": {
            "preparation_audit": {
                "path": str(PREPARATION_AUDIT_PATH),
                "sha256": sha256_file(PREPARATION_AUDIT_PATH),
                "status": preparation_audit.get("status"),
                "prepared_patch_count": preparation.get("output_row_count"),
                "prepared_depth_classes": sorted(observed_classes),
            },
            "reconstruction_audit": {
                "path": str(RECONSTRUCTION_AUDIT_PATH),
                "sha256": sha256_file(RECONSTRUCTION_AUDIT_PATH),
                "status": reconstruction_audit.get("status"),
                "multi_patch_mapped_cuvette_count": multi_patch_count,
                "multi_borough_mapped_cuvette_count": multi_borough_count,
                "mixed_depth_class_mapped_cuvette_count": mixed_depth_count,
                "same_class_connected_pair_count": same_class_connected_pairs,
                "cross_class_connected_pair_count": cross_class_connected_pairs,
            },
        },
        "conclusion": conclusion,
        "next_stage_contract": {
            "semantic_question_resolved": True,
            "stage4_outputs_accepted": True,
            "stage4_count_features_accepted_for_training": True,
            "final_feature_prefix": "mapped_cuvette_",
            "remaining_stage": "build and validate the training-ready 540-row feature table",
        },
    }

    atomic_write_json(
        OUTPUT_AUDIT_PATH,
        TEMP_OUTPUT_AUDIT_PATH,
        audit,
    )

    print("===== SOURCE POLYGON SEMANTICS AUDIT =====")
    print("status: PASS")
    print(
        "source row: mapped cuvette footprint or administrative fragment "
        "of one"
    )
    print("depth class: maximum water height required to fill the cuvette")
    print("Stage 4 outputs accepted: yes")
    print("final feature prefix: mapped_cuvette_")
    print(f"audit: {OUTPUT_AUDIT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        if TEMP_OUTPUT_AUDIT_PATH.exists():
            TEMP_OUTPUT_AUDIT_PATH.unlink()

        print(
            f"{type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        raise
