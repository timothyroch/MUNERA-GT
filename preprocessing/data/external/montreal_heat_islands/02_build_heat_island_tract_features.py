#!/usr/bin/env python3
"""Build 2020/2023 tract-level Montréal heat-island features for the 540 benchmark tracts."""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
from shapely.ops import unary_union
from shapely.validation import explain_validity

try:
    from shapely import make_valid
except ImportError:
    def make_valid(geometry):
        return geometry if geometry.is_valid else geometry.buffer(0)


ROOT = Path("data/external/montreal_heat_islands")
RAW_ROOT = ROOT / "raw"
OUTPUT_ROOT = ROOT / "output"

BENCHMARK_TABLE = Path(
    "urban_graph_benchmark/outputs/mtl_311_water_v0/"
    "datasets/tract_static_features.parquet"
)
TRACT_GEOMETRIES = Path(
    "data/spatial_frame_population_2021/output/"
    "clean_quebec_census_tract_spatial_frame_with_population_2021.parquet"
)

YEARS = (2020, 2023)
EXPECTED_TRACTS = 540
EXPECTED_CLASSES = (1, 2, 3, 4, 5)
EXPECTED_LABELS = {
    1: "Îlot de fraîcheur",
    2: "Température plus froide que la moyenne",
    3: "Température plus proche de la moyenne",
    4: "Température plus chaude que la moyenne (à risque)",
    5: "Îlot de chaleur",
}
SOURCE_FILES = {
    year: RAW_ROOT / str(year) / f"ilots-de-chaleur-images-satellite-{year}.shp"
    for year in YEARS
}

AREA_TOLERANCE_M2 = 1.0
RELATIVE_AREA_TOLERANCE = 1e-8
FULL_COVERAGE_TOLERANCE = 1e-6


def canonicalize_id(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        return f"{float(text):.2f}"
    except (TypeError, ValueError):
        return text


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def polygonal_only(geometry):
    if geometry is None or geometry.is_empty:
        return GeometryCollection()
    repaired = make_valid(geometry)
    if isinstance(repaired, (Polygon, MultiPolygon)):
        return repaired
    if isinstance(repaired, GeometryCollection):
        parts = [
            part for part in repaired.geoms
            if isinstance(part, (Polygon, MultiPolygon)) and not part.is_empty
        ]
        return unary_union(parts) if parts else GeometryCollection()
    return GeometryCollection()


def normalized_entropy(values: list[float]) -> float | None:
    positive = [value for value in values if value > 0.0]
    if not positive:
        return None
    return -sum(value * math.log(value) for value in positive) / math.log(5)


def load_benchmark_ids() -> tuple[list[str], dict[str, Any]]:
    if not BENCHMARK_TABLE.exists():
        raise FileNotFoundError(BENCHMARK_TABLE)
    table = pd.read_parquet(BENCHMARK_TABLE, columns=["zone_id"])
    ids = [canonicalize_id(value) for value in table["zone_id"]]
    if len(ids) != EXPECTED_TRACTS:
        raise ValueError(f"Expected 540 benchmark rows, observed {len(ids)}.")
    if any(not value for value in ids):
        raise ValueError("Benchmark contains empty zone_id values.")
    if len(set(ids)) != EXPECTED_TRACTS:
        duplicates = [value for value, count in Counter(ids).items() if count > 1]
        raise ValueError(f"Duplicate benchmark IDs: {duplicates[:20]}")
    return ids, {
        "path": str(BENCHMARK_TABLE),
        "sha256": sha256_file(BENCHMARK_TABLE),
        "row_count": len(ids),
        "unique_zone_id_count": len(set(ids)),
    }


def load_tracts(benchmark_ids: list[str]) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    if not TRACT_GEOMETRIES.exists():
        raise FileNotFoundError(TRACT_GEOMETRIES)
    tracts = gpd.read_parquet(TRACT_GEOMETRIES)
    for column in ("unit_id", "geometry"):
        if column not in tracts.columns:
            raise ValueError(f"Missing tract column {column!r}.")
    if tracts.crs is None:
        raise ValueError("Tract geometry CRS is missing.")

    tracts = tracts[["unit_id", "geometry"]].copy()
    tracts["zone_id"] = tracts["unit_id"].map(canonicalize_id)
    if tracts["zone_id"].duplicated().any():
        raise ValueError("Duplicate unit_id values in tract geometry table.")

    lookup = tracts.set_index("zone_id")
    missing = [zone_id for zone_id in benchmark_ids if zone_id not in lookup.index]
    if missing:
        raise ValueError(f"Missing {len(missing)} benchmark geometries: {missing[:20]}")

    selected = lookup.loc[benchmark_ids].reset_index()
    selected = gpd.GeoDataFrame(selected, geometry="geometry", crs=tracts.crs)
    invalid_before = int((~selected.geometry.is_valid).sum())
    invalid_details = [
        {"zone_id": row.zone_id, "reason": explain_validity(row.geometry)}
        for row in selected.loc[~selected.geometry.is_valid].itertuples()
    ]
    if invalid_before:
        selected["geometry"] = selected.geometry.apply(polygonal_only)

    if selected.geometry.isna().any() or selected.geometry.is_empty.any():
        raise ValueError("Null or empty benchmark tract geometry after repair.")
    invalid_after = int((~selected.geometry.is_valid).sum())
    if invalid_after:
        raise ValueError(f"{invalid_after} benchmark geometries remain invalid.")

    selected["tract_area_m2"] = selected.geometry.area.astype(float)
    if (selected["tract_area_m2"] <= 0).any():
        raise ValueError("Non-positive tract area detected.")

    return selected, {
        "path": str(TRACT_GEOMETRIES),
        "sha256": sha256_file(TRACT_GEOMETRIES),
        "crs": str(selected.crs),
        "epsg": selected.crs.to_epsg(),
        "matched_tract_count": len(selected),
        "invalid_before_repair": invalid_before,
        "invalid_after_repair": invalid_after,
        "invalid_details": invalid_details,
        "bounds": [float(value) for value in selected.total_bounds],
    }


def load_heat_layer(year: int, target_crs) -> tuple[gpd.GeoDataFrame, dict[str, Any]]:
    path = SOURCE_FILES[year]
    if not path.exists():
        raise FileNotFoundError(path)
    layer = gpd.read_file(path)
    for column in ("Temp_Class", "Legende", "geometry"):
        if column not in layer.columns:
            raise ValueError(f"{year}: missing source column {column!r}.")
    if layer.crs is None:
        raise ValueError(f"{year}: source CRS is missing.")

    layer = layer[["Temp_Class", "Legende", "geometry"]].copy()
    layer["Temp_Class"] = pd.to_numeric(layer["Temp_Class"], errors="raise").astype(int)
    layer["Legende"] = layer["Legende"].astype(str).str.strip()

    classes = tuple(sorted(layer["Temp_Class"].tolist()))
    if classes != EXPECTED_CLASSES:
        raise ValueError(f"{year}: expected classes {EXPECTED_CLASSES}, observed {classes}.")
    if layer["Temp_Class"].duplicated().any():
        raise ValueError(f"{year}: duplicate temperature classes.")
    for temp_class, label in EXPECTED_LABELS.items():
        observed = layer.loc[layer["Temp_Class"] == temp_class, "Legende"].iloc[0]
        if observed != label:
            raise ValueError(
                f"{year}: class {temp_class} label mismatch: {observed!r} != {label!r}."
            )

    source_crs = layer.crs
    source_bounds = [float(value) for value in layer.total_bounds]
    invalid_before = int((~layer.geometry.is_valid).sum())
    invalid_details = [
        {
            "temp_class": int(row.Temp_Class),
            "reason": explain_validity(row.geometry),
        }
        for row in layer.loc[~layer.geometry.is_valid].itertuples()
    ]
    layer["geometry"] = layer.geometry.apply(polygonal_only)
    if layer.geometry.isna().any() or layer.geometry.is_empty.any():
        raise ValueError(f"{year}: null or empty source geometry after repair.")
    invalid_after = int((~layer.geometry.is_valid).sum())
    if invalid_after:
        raise ValueError(f"{year}: {invalid_after} source geometries remain invalid.")

    layer = layer.to_crs(target_crs)
    layer["geometry"] = layer.geometry.apply(polygonal_only)

    overlap_records = []
    for left_class in EXPECTED_CLASSES:
        left = layer.loc[layer["Temp_Class"] == left_class, "geometry"].iloc[0]
        for right_class in EXPECTED_CLASSES:
            if right_class <= left_class:
                continue
            right = layer.loc[layer["Temp_Class"] == right_class, "geometry"].iloc[0]
            area = float(left.intersection(right).area)
            overlap_records.append({
                "left_class": left_class,
                "right_class": right_class,
                "overlap_area_m2": area,
            })
            if area > AREA_TOLERANCE_M2:
                raise ValueError(
                    f"{year}: class overlap {left_class}/{right_class} = {area:.3f} m²."
                )

    source_union = unary_union(layer.geometry.tolist())
    return layer, {
        "year": year,
        "path": str(path),
        "sha256": sha256_file(path),
        "source_crs": str(source_crs),
        "source_epsg": source_crs.to_epsg(),
        "source_bounds": source_bounds,
        "target_crs": str(target_crs),
        "target_epsg": target_crs.to_epsg(),
        "invalid_before_repair": invalid_before,
        "invalid_after_repair": invalid_after,
        "invalid_details": invalid_details,
        "class_area_m2": {
            str(int(row.Temp_Class)): float(row.geometry.area)
            for row in layer.itertuples()
        },
        "union_area_m2": float(source_union.area),
        "pairwise_overlaps": overlap_records,
    }


def build_year(
    year: int,
    tracts: gpd.GeoDataFrame,
    heat_layer: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    class_geometries = {
        int(row.Temp_Class): row.geometry
        for row in heat_layer.itertuples()
    }
    source_union = unary_union(list(class_geometries.values()))
    feature_rows = []
    bridge_rows = []
    partition_failures = []

    for tract in tracts.itertuples():
        zone_id = str(tract.zone_id)
        unit_id = str(tract.unit_id)
        tract_geometry = tract.geometry
        tract_area = float(tract.tract_area_m2)
        coverage_area = float(tract_geometry.intersection(source_union).area)
        coverage_fraction = min(1.0, max(0.0, coverage_area / tract_area))

        class_areas = {}
        for temp_class in EXPECTED_CLASSES:
            area = float(tract_geometry.intersection(class_geometries[temp_class]).area)
            if abs(area) < 1e-9:
                area = 0.0
            class_areas[temp_class] = area
            if area > 0.0:
                bridge_rows.append({
                    "zone_id": zone_id,
                    "unit_id": unit_id,
                    "source_year": year,
                    "temp_class": temp_class,
                    "legend": EXPECTED_LABELS[temp_class],
                    "intersection_area_m2": area,
                    "fraction_of_tract_area": area / tract_area,
                    "fraction_of_covered_area": (
                        area / coverage_area if coverage_area > 0 else np.nan
                    ),
                })

        summed_class_area = float(sum(class_areas.values()))
        partition_difference = summed_class_area - coverage_area
        tolerance = max(AREA_TOLERANCE_M2, RELATIVE_AREA_TOLERANCE * tract_area)
        if abs(partition_difference) > tolerance:
            partition_failures.append({
                "zone_id": zone_id,
                "difference_m2": partition_difference,
                "tolerance_m2": tolerance,
            })

        if coverage_fraction <= FULL_COVERAGE_TOLERANCE:
            coverage_status = "none"
        elif coverage_fraction >= 1.0 - FULL_COVERAGE_TOLERANCE:
            coverage_status = "full"
        else:
            coverage_status = "partial"

        if coverage_area > 0:
            probabilities = [class_areas[c] / coverage_area for c in EXPECTED_CLASSES]
            dominant_class = min(
                EXPECTED_CLASSES,
                key=lambda c: (-class_areas[c], c),
            )
            weighted_class = sum(c * class_areas[c] for c in EXPECTED_CLASSES) / coverage_area
            entropy = normalized_entropy(probabilities)
        else:
            dominant_class = None
            weighted_class = None
            entropy = None

        row = {
            "zone_id": zone_id,
            "unit_id": unit_id,
            "source_year": year,
            "tract_area_m2": tract_area,
            "heat_layer_coverage_area_m2": coverage_area,
            "heat_layer_coverage_fraction": coverage_fraction,
            "heat_layer_coverage_status": coverage_status,
            "heat_layer_has_coverage": coverage_area > 0,
            "heat_layer_full_coverage": coverage_status == "full",
            "class_area_partition_difference_m2": partition_difference,
            "dominant_heat_class_on_covered_area": dominant_class,
            "area_weighted_heat_class_on_covered_area": weighted_class,
            "heat_class_entropy_on_covered_area": entropy,
        }

        for temp_class in EXPECTED_CLASSES:
            area = class_areas[temp_class]
            row[f"heat_class_{temp_class}_area_m2"] = area
            row[f"heat_class_{temp_class}_fraction_of_tract"] = area / tract_area
            row[f"heat_class_{temp_class}_fraction_of_covered_area"] = (
                area / coverage_area if coverage_area > 0 else np.nan
            )

        row["cool_classes_1_2_fraction_of_tract"] = (
            class_areas[1] + class_areas[2]
        ) / tract_area
        row["neutral_class_3_fraction_of_tract"] = class_areas[3] / tract_area
        row["warm_risk_classes_4_5_fraction_of_tract"] = (
            class_areas[4] + class_areas[5]
        ) / tract_area
        row["heat_island_class_5_fraction_of_tract"] = class_areas[5] / tract_area

        row["cool_classes_1_2_fraction_of_covered_area"] = (
            (class_areas[1] + class_areas[2]) / coverage_area
            if coverage_area > 0 else np.nan
        )
        row["neutral_class_3_fraction_of_covered_area"] = (
            class_areas[3] / coverage_area if coverage_area > 0 else np.nan
        )
        row["warm_risk_classes_4_5_fraction_of_covered_area"] = (
            (class_areas[4] + class_areas[5]) / coverage_area
            if coverage_area > 0 else np.nan
        )
        row["heat_island_class_5_fraction_of_covered_area"] = (
            class_areas[5] / coverage_area if coverage_area > 0 else np.nan
        )
        feature_rows.append(row)

    features = pd.DataFrame(feature_rows)
    bridge = pd.DataFrame(bridge_rows)

    if len(features) != EXPECTED_TRACTS:
        raise ValueError(f"{year}: expected 540 rows, observed {len(features)}.")
    if features["zone_id"].duplicated().any():
        raise ValueError(f"{year}: duplicate output zone_id values.")
    if partition_failures:
        raise ValueError(
            f"{year}: {len(partition_failures)} partition failures: "
            f"{partition_failures[:5]}"
        )

    return features, bridge, {
        "year": year,
        "tract_feature_row_count": len(features),
        "unique_zone_id_count": int(features["zone_id"].nunique()),
        "bridge_row_count": len(bridge),
        "coverage_status_counts": {
            str(key): int(value)
            for key, value in features["heat_layer_coverage_status"]
            .value_counts()
            .sort_index()
            .items()
        },
        "coverage_fraction_min": float(features["heat_layer_coverage_fraction"].min()),
        "coverage_fraction_median": float(features["heat_layer_coverage_fraction"].median()),
        "coverage_fraction_max": float(features["heat_layer_coverage_fraction"].max()),
        "max_absolute_partition_difference_m2": float(
            features["class_area_partition_difference_m2"].abs().max()
        ),
        "class_total_intersection_area_m2": {
            str(c): float(features[f"heat_class_{c}_area_m2"].sum())
            for c in EXPECTED_CLASSES
        },
    }


def write_pair(frame: pd.DataFrame, stem: str) -> None:
    parquet_path = OUTPUT_ROOT / f"{stem}.parquet"
    csv_path = OUTPUT_ROOT / f"{stem}.csv"
    parquet_tmp = OUTPUT_ROOT / f".{stem}.parquet.tmp"
    csv_tmp = OUTPUT_ROOT / f".{stem}.csv.tmp"
    frame.to_parquet(parquet_tmp, index=False, compression="zstd")
    frame.to_csv(csv_tmp, index=False)
    os.replace(parquet_tmp, parquet_path)
    os.replace(csv_tmp, csv_path)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    benchmark_ids, benchmark_audit = load_benchmark_ids()
    tracts, tract_audit = load_tracts(benchmark_ids)

    yearly_features = []
    yearly_bridges = []
    source_audits = {}
    processing_audits = {}

    for year in YEARS:
        heat_layer, source_audit = load_heat_layer(year, tracts.crs)
        features, bridge, processing_audit = build_year(year, tracts, heat_layer)
        write_pair(features, f"montreal_tract_heat_island_features_{year}")
        yearly_features.append(features)
        yearly_bridges.append(bridge)
        source_audits[str(year)] = source_audit
        processing_audits[str(year)] = processing_audit

    long_features = pd.concat(yearly_features, ignore_index=True)
    bridge = pd.concat(yearly_bridges, ignore_index=True)
    write_pair(long_features, "montreal_tract_heat_island_features_long")
    write_pair(bridge, "heat_island_tract_class_intersections")

    audit = {
        "report_schema_version": "1.0",
        "status": "PASS",
        "dataset": {
            "name": "Montréal heat-island satellite classifications",
            "source_years": list(YEARS),
            "benchmark_tract_count": EXPECTED_TRACTS,
        },
        "scientific_contract": {
            "cross_year_change_features_generated": False,
            "reason": (
                "The five classes are processed as year-relative categories, "
                "not as a shared absolute-temperature scale."
            ),
            "source_shape_area_used": False,
            "source_shape_leng_used": False,
            "areas_recomputed_from_repaired_geometry": True,
            "imputation_performed": False,
            "zero_coverage_policy": (
                "Preserve the tract; tract-area fractions are zero, covered-area "
                "fractions are null, and coverage flags remain explicit."
            ),
        },
        "processor": {
            "file": str(Path(__file__)),
            "sha256": sha256_file(Path(__file__).resolve()),
            "python_version": sys.version,
            "geopandas_version": gpd.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
        "benchmark_input": benchmark_audit,
        "tract_geometry_input": tract_audit,
        "heat_source_inputs": source_audits,
        "processing_results": processing_audits,
    }

    audit_path = OUTPUT_ROOT / "heat_island_processing_audit.json"
    audit_tmp = OUTPUT_ROOT / ".heat_island_processing_audit.json.tmp"
    audit_tmp.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(audit_tmp, audit_path)

    print("===== MONTRÉAL HEAT-ISLAND TRACT FEATURES =====")
    print("status: PASS")
    for year in YEARS:
        result = processing_audits[str(year)]
        print(f"YEAR {year}")
        print("  rows:", result["tract_feature_row_count"])
        print("  bridge rows:", result["bridge_row_count"])
        print("  coverage:", result["coverage_status_counts"])
        print(
            "  coverage fraction min/median/max:",
            result["coverage_fraction_min"],
            result["coverage_fraction_median"],
            result["coverage_fraction_max"],
        )
        print(
            "  max partition difference m²:",
            result["max_absolute_partition_difference_m2"],
        )
    print("outputs:")
    for path in sorted(OUTPUT_ROOT.iterdir()):
        if path.is_file():
            print(" -", path)


if __name__ == "__main__":
    main()
