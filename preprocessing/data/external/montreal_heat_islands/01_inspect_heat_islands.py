from __future__ import annotations

import json
import math
import re
import sys
from itertools import combinations
from pathlib import Path
from typing import Any

try:
    import geopandas as gpd
    import numpy as np
    import pandas as pd
    from shapely.geometry import GeometryCollection, MultiPolygon, Polygon
    from shapely.validation import explain_validity
except ImportError as error:
    raise SystemExit(
        "Missing geospatial dependency. Install geopandas, shapely, "
        "pandas, numpy and pyproj before running this inspection."
    ) from error

try:
    from shapely import make_valid
except ImportError:

    def make_valid(geometry):
        return geometry if geometry.is_valid else geometry.buffer(0)


DATASET_ROOT = Path("data/external/montreal_heat_islands")
RAW_ROOT = DATASET_ROOT / "raw"
OUTPUT_ROOT = DATASET_ROOT / "inspection"

YEARS = (2020, 2023)

EXPECTED_CLASS_LABELS = {
    1: "Îlot de fraîcheur",
    2: "Température plus froide que la moyenne",
    3: "Température plus proche de la moyenne",
    4: "Température plus chaude que la moyenne (à risque)",
    5: "Îlot de chaleur",
}

REQUIRED_COLUMNS = {
    "Temp_Class",
    "Shape_Area",
    "Shape_Leng",
    "Legende",
}

AREA_TOLERANCE_M2 = 1.0
OVERLAP_TOLERANCE_M2 = 1.0


def python_scalar(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (np.integer,)):
        return int(value)

    if isinstance(value, (np.floating,)):
        if np.isnan(value):
            return None
        return float(value)

    if isinstance(value, (np.bool_,)):
        return bool(value)

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


def union_all(geometries):
    series = gpd.GeoSeries(geometries)

    if hasattr(series, "union_all"):
        return series.union_all()

    return series.unary_union


def polygon_parts(geometry) -> list[Polygon]:
    if geometry is None or geometry.is_empty:
        return []

    if isinstance(geometry, Polygon):
        return [geometry]

    if isinstance(geometry, MultiPolygon):
        return list(geometry.geoms)

    if isinstance(geometry, GeometryCollection):
        parts: list[Polygon] = []

        for child in geometry.geoms:
            parts.extend(polygon_parts(child))

        return parts

    return []


def count_vertices(geometry) -> int:
    total = 0

    for polygon in polygon_parts(geometry):
        total += len(polygon.exterior.coords)

        for ring in polygon.interiors:
            total += len(ring.coords)

    return total


def count_holes(geometry) -> int:
    return sum(
        len(polygon.interiors)
        for polygon in polygon_parts(geometry)
    )


def safe_relative_error(observed: float | None, expected: float) -> float | None:
    if observed is None or not math.isfinite(observed):
        return None

    if expected == 0:
        return 0.0 if observed == 0 else None

    return abs(observed - expected) / abs(expected)


def extract_metadata_clues(xml_path: Path) -> dict[str, Any]:
    text = xml_path.read_text(
        encoding="utf-8",
        errors="replace",
    )

    compact = re.sub(r"\s+", " ", text)

    clues: dict[str, Any] = {
        "xml_file": str(xml_path),
        "reclassify_occurrences": len(
            re.findall(
                r"Reclassify",
                compact,
                flags=re.IGNORECASE,
            )
        ),
        "calculate_field_occurrences": len(
            re.findall(
                r"CalculateField",
                compact,
                flags=re.IGNORECASE,
            )
        ),
        "temperature_occurrences": len(
            re.findall(
                r"Temperature",
                compact,
                flags=re.IGNORECASE,
            )
        ),
    }

    threshold_patterns = [
        r"One standard deviation&quot;\s*&quot;([^&]+)&quot;",
        r'One standard deviation"\s*"([^"]+)"',
        r"Manual interval.*?(\d+,\d+.*?\d+)",
    ]

    threshold_candidates: list[str] = []

    for pattern in threshold_patterns:
        for match in re.findall(
            pattern,
            compact,
            flags=re.IGNORECASE,
        ):
            cleaned = re.sub(r"\s+", " ", match).strip()

            if cleaned and cleaned not in threshold_candidates:
                threshold_candidates.append(cleaned)

    clues["threshold_candidates"] = threshold_candidates[:20]

    process_snippets: list[str] = []

    for term in ("ReclassifyField", "CalculateField"):
        for match in re.finditer(
            term,
            compact,
            flags=re.IGNORECASE,
        ):
            start = max(0, match.start() - 100)
            end = min(len(compact), match.end() + 500)
            snippet = compact[start:end]

            if snippet not in process_snippets:
                process_snippets.append(snippet)

    clues["process_snippets"] = process_snippets[:30]

    return clues


def inspect_year(year: int) -> tuple[gpd.GeoDataFrame, dict[str, Any], pd.DataFrame]:
    year_root = RAW_ROOT / str(year)
    stem = f"ilots-de-chaleur-images-satellite-{year}"

    shp_path = year_root / f"{stem}.shp"
    prj_path = year_root / f"{stem}.prj"
    cpg_path = year_root / f"{stem}.cpg"
    xml_path = year_root / f"{stem}.shp.xml"

    required_files = (
        shp_path,
        prj_path,
        cpg_path,
        xml_path,
    )

    missing_files = [
        str(path)
        for path in required_files
        if not path.exists()
    ]

    if missing_files:
        raise FileNotFoundError(
            "Missing required source files:\n"
            + "\n".join(missing_files)
        )

    gdf = gpd.read_file(shp_path)

    missing_columns = sorted(
        REQUIRED_COLUMNS.difference(gdf.columns)
    )

    if missing_columns:
        raise ValueError(
            f"{year}: missing required columns: {missing_columns}"
        )

    gdf = gdf.copy()

    gdf["Temp_Class"] = pd.to_numeric(
        gdf["Temp_Class"],
        errors="raise",
    ).astype("int64")

    report: dict[str, Any] = {
        "year": year,
        "source_path": str(shp_path),
        "source_size_bytes": shp_path.stat().st_size,
        "encoding": cpg_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).strip(),
        "prj_wkt": prj_path.read_text(
            encoding="utf-8",
            errors="replace",
        ).strip(),
        "row_count": len(gdf),
        "columns": list(gdf.columns),
        "crs": str(gdf.crs),
        "epsg": (
            gdf.crs.to_epsg()
            if gdf.crs is not None
            else None
        ),
        "is_projected": (
            bool(gdf.crs.is_projected)
            if gdf.crs is not None
            else None
        ),
        "bounds": [
            float(value)
            for value in gdf.total_bounds
        ],
        "geometry_type_counts": {
            str(key): int(value)
            for key, value in gdf.geometry.geom_type.value_counts(
                dropna=False
            ).items()
        },
        "null_geometry_count": int(gdf.geometry.isna().sum()),
        "empty_geometry_count": int(gdf.geometry.is_empty.sum()),
        "valid_geometry_count": int(gdf.geometry.is_valid.sum()),
        "invalid_geometry_count": int(
            (~gdf.geometry.is_valid).sum()
        ),
        "duplicate_class_count": int(
            gdf["Temp_Class"].duplicated().sum()
        ),
        "class_values": sorted(
            int(value)
            for value in gdf["Temp_Class"].unique()
        ),
        "metadata": extract_metadata_clues(xml_path),
        "warnings": [],
        "errors": [],
    }

    if len(gdf) != 5:
        report["errors"].append(
            f"Expected 5 class records, found {len(gdf)}."
        )

    expected_classes = set(EXPECTED_CLASS_LABELS)
    actual_classes = set(gdf["Temp_Class"])

    if actual_classes != expected_classes:
        report["errors"].append(
            "Unexpected temperature classes. "
            f"Expected {sorted(expected_classes)}, "
            f"found {sorted(actual_classes)}."
        )

    if gdf["Temp_Class"].duplicated().any():
        report["errors"].append(
            "Temperature classes are not unique."
        )

    if gdf.crs is None:
        report["errors"].append("The source has no CRS.")

    elif not gdf.crs.is_projected:
        report["errors"].append(
            "The source CRS is not projected; metric areas "
            "would not be directly valid."
        )

    if gdf.geometry.isna().any():
        report["errors"].append(
            "The source contains null geometries."
        )

    if gdf.geometry.is_empty.any():
        report["errors"].append(
            "The source contains empty geometries."
        )

    invalid_details: list[dict[str, Any]] = []

    for row_index, row in gdf.iterrows():
        geometry = row.geometry

        if geometry is not None and not geometry.is_valid:
            invalid_details.append(
                {
                    "row_index": int(row_index),
                    "temp_class": int(row["Temp_Class"]),
                    "reason": explain_validity(geometry),
                }
            )

    report["invalid_geometry_details"] = invalid_details

    if invalid_details:
        report["warnings"].append(
            "Invalid geometries were found. Diagnostic "
            "calculations use temporary make-valid geometries; "
            "the source files remain unchanged."
        )

    gdf["_inspection_geometry"] = gdf.geometry.apply(make_valid)

    metric_rows: list[dict[str, Any]] = []

    for row_index, row in gdf.sort_values("Temp_Class").iterrows():
        temp_class = int(row["Temp_Class"])
        geometry = row["_inspection_geometry"]

        actual_area_m2 = float(geometry.area)
        actual_perimeter_m = float(geometry.length)

        source_area = pd.to_numeric(
            pd.Series([row["Shape_Area"]]),
            errors="coerce",
        ).iloc[0]

        source_length = pd.to_numeric(
            pd.Series([row["Shape_Leng"]]),
            errors="coerce",
        ).iloc[0]

        source_area_value = (
            None
            if pd.isna(source_area)
            else float(source_area)
        )

        source_length_value = (
            None
            if pd.isna(source_length)
            else float(source_length)
        )

        observed_label = str(row["Legende"]).strip()
        expected_label = EXPECTED_CLASS_LABELS.get(temp_class)

        metric_rows.append(
            {
                "year": year,
                "row_index": int(row_index),
                "temp_class": temp_class,
                "legend": observed_label,
                "expected_legend": expected_label,
                "legend_matches_expected": (
                    observed_label == expected_label
                ),
                "geometry_type": geometry.geom_type,
                "is_valid_original": bool(row.geometry.is_valid),
                "is_valid_for_metrics": bool(geometry.is_valid),
                "polygon_part_count": len(
                    polygon_parts(geometry)
                ),
                "hole_count": count_holes(geometry),
                "vertex_count": count_vertices(geometry),
                "actual_area_m2": actual_area_m2,
                "actual_perimeter_m": actual_perimeter_m,
                "source_shape_area": source_area_value,
                "source_shape_leng": source_length_value,
                "source_area_relative_error": safe_relative_error(
                    source_area_value,
                    actual_area_m2,
                ),
                "source_length_relative_error": safe_relative_error(
                    source_length_value,
                    actual_perimeter_m,
                ),
                "xmin": float(geometry.bounds[0]),
                "ymin": float(geometry.bounds[1]),
                "xmax": float(geometry.bounds[2]),
                "ymax": float(geometry.bounds[3]),
            }
        )

    metrics = pd.DataFrame(metric_rows)

    mismatched_labels = metrics.loc[
        ~metrics["legend_matches_expected"]
    ]

    if not mismatched_labels.empty:
        report["errors"].append(
            "One or more class labels do not match the expected "
            "five-class legend."
        )

    source_area_errors = metrics[
        "source_area_relative_error"
    ].dropna()

    source_length_errors = metrics[
        "source_length_relative_error"
    ].dropna()

    report["source_shape_area_max_relative_error"] = (
        float(source_area_errors.max())
        if not source_area_errors.empty
        else None
    )

    report["source_shape_leng_max_relative_error"] = (
        float(source_length_errors.max())
        if not source_length_errors.empty
        else None
    )

    source_area_length_equal = np.isclose(
        metrics["source_shape_area"].astype(float),
        metrics["source_shape_leng"].astype(float),
        rtol=0.0,
        atol=1e-6,
        equal_nan=False,
    )

    report["source_shape_area_equals_shape_leng_all_rows"] = bool(
        source_area_length_equal.all()
    )

    if source_area_length_equal.all():
        report["warnings"].append(
            "Shape_Area and Shape_Leng are identical in every "
            "record. At least one source geometry field is invalid "
            "and must not be used for model features."
        )

    repaired_geometries = list(
        gdf["_inspection_geometry"]
    )

    summed_area_m2 = float(
        sum(geometry.area for geometry in repaired_geometries)
    )

    union_geometry = union_all(repaired_geometries)
    union_area_m2 = float(union_geometry.area)

    internal_overlap_area_m2 = max(
        0.0,
        summed_area_m2 - union_area_m2,
    )

    report["summed_class_area_m2"] = summed_area_m2
    report["union_area_m2"] = union_area_m2
    report["internal_overlap_area_m2"] = (
        internal_overlap_area_m2
    )
    report["internal_overlap_fraction_of_union"] = (
        internal_overlap_area_m2 / union_area_m2
        if union_area_m2 > 0
        else None
    )

    pairwise_relations: list[dict[str, Any]] = []

    sorted_gdf = gdf.sort_values("Temp_Class")

    for (_, left), (_, right) in combinations(
        sorted_gdf.iterrows(),
        2,
    ):
        left_geometry = left["_inspection_geometry"]
        right_geometry = right["_inspection_geometry"]

        intersection = left_geometry.intersection(
            right_geometry
        )

        pairwise_relations.append(
            {
                "left_class": int(left["Temp_Class"]),
                "right_class": int(right["Temp_Class"]),
                "intersects": bool(
                    left_geometry.intersects(right_geometry)
                ),
                "touches": bool(
                    left_geometry.touches(right_geometry)
                ),
                "overlap_area_m2": float(
                    intersection.area
                ),
            }
        )

    report["pairwise_class_relations"] = pairwise_relations

    meaningful_overlaps = [
        relation
        for relation in pairwise_relations
        if relation["overlap_area_m2"]
        > OVERLAP_TOLERANCE_M2
    ]

    if meaningful_overlaps:
        report["warnings"].append(
            "Temperature-class geometries overlap by more than "
            f"{OVERLAP_TOLERANCE_M2} m². Class-area fractions "
            "must not be summed without union handling."
        )

    area_weighted_class = (
        (
            metrics["temp_class"]
            * metrics["actual_area_m2"]
        ).sum()
        / metrics["actual_area_m2"].sum()
    )

    report["area_weighted_temperature_class"] = float(
        area_weighted_class
    )

    gdf = gdf.drop(
        columns=["_inspection_geometry"]
    )

    return gdf, report, metrics


def build_transition_matrix(
    gdf_2020: gpd.GeoDataFrame,
    gdf_2023: gpd.GeoDataFrame,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if gdf_2020.crs is None or gdf_2023.crs is None:
        raise ValueError(
            "Both years must have a CRS for transition analysis."
        )

    comparison_crs = gdf_2023.crs

    left = gdf_2020.to_crs(comparison_crs).copy()
    right = gdf_2023.copy()

    left["geometry"] = left.geometry.apply(make_valid)
    right["geometry"] = right.geometry.apply(make_valid)

    rows: list[dict[str, Any]] = []

    for _, source_row in left.sort_values(
        "Temp_Class"
    ).iterrows():
        for _, target_row in right.sort_values(
            "Temp_Class"
        ).iterrows():
            intersection = source_row.geometry.intersection(
                target_row.geometry
            )

            rows.append(
                {
                    "source_year": 2020,
                    "target_year": 2023,
                    "source_class": int(
                        source_row["Temp_Class"]
                    ),
                    "target_class": int(
                        target_row["Temp_Class"]
                    ),
                    "intersection_area_m2": float(
                        intersection.area
                    ),
                }
            )

    transition_long = pd.DataFrame(rows)

    transition_matrix = transition_long.pivot(
        index="source_class",
        columns="target_class",
        values="intersection_area_m2",
    ).fillna(0.0)

    transition_matrix.index.name = "source_class_2020"
    transition_matrix.columns = [
        f"target_class_2023_{int(column)}"
        for column in transition_matrix.columns
    ]

    union_2020 = union_all(left.geometry)
    union_2023 = union_all(right.geometry)

    shared_coverage = union_2020.intersection(union_2023)
    coverage_2020_only = union_2020.difference(union_2023)
    coverage_2023_only = union_2023.difference(union_2020)

    common_area = float(shared_coverage.area)

    stable_area = float(
        transition_long.loc[
            transition_long["source_class"]
            == transition_long["target_class"],
            "intersection_area_m2",
        ].sum()
    )

    warming_area = float(
        transition_long.loc[
            transition_long["target_class"]
            > transition_long["source_class"],
            "intersection_area_m2",
        ].sum()
    )

    cooling_area = float(
        transition_long.loc[
            transition_long["target_class"]
            < transition_long["source_class"],
            "intersection_area_m2",
        ].sum()
    )

    summary = {
        "comparison_crs": str(comparison_crs),
        "comparison_epsg": comparison_crs.to_epsg(),
        "coverage_2020_area_m2": float(union_2020.area),
        "coverage_2023_area_m2": float(union_2023.area),
        "common_coverage_area_m2": common_area,
        "coverage_2020_only_area_m2": float(
            coverage_2020_only.area
        ),
        "coverage_2023_only_area_m2": float(
            coverage_2023_only.area
        ),
        "stable_class_area_m2": stable_area,
        "warming_transition_area_m2": warming_area,
        "cooling_transition_area_m2": cooling_area,
        "stable_class_fraction_of_common_area": (
            stable_area / common_area
            if common_area > 0
            else None
        ),
        "warming_fraction_of_common_area": (
            warming_area / common_area
            if common_area > 0
            else None
        ),
        "cooling_fraction_of_common_area": (
            cooling_area / common_area
            if common_area > 0
            else None
        ),
    }

    return transition_long, summary


def main() -> None:
    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    source_frames: dict[int, gpd.GeoDataFrame] = {}
    reports: dict[int, dict[str, Any]] = {}
    metric_frames: list[pd.DataFrame] = []

    for year in YEARS:
        gdf, report, metrics = inspect_year(year)

        source_frames[year] = gdf
        reports[year] = report
        metric_frames.append(metrics)

    all_metrics = pd.concat(
        metric_frames,
        ignore_index=True,
    )

    transition_long, transition_summary = (
        build_transition_matrix(
            source_frames[2020],
            source_frames[2023],
        )
    )

    final_report = {
        "dataset": "montreal_heat_islands",
        "source_years": list(YEARS),
        "inspection_is_read_only": True,
        "year_reports": {
            str(year): report
            for year, report in reports.items()
        },
        "cross_year_transition_summary": (
            transition_summary
        ),
    }

    metrics_path = (
        OUTPUT_ROOT
        / "heat_island_class_geometry_metrics.csv"
    )

    transition_long_path = (
        OUTPUT_ROOT
        / "heat_island_transition_2020_to_2023_long.csv"
    )

    transition_matrix_path = (
        OUTPUT_ROOT
        / "heat_island_transition_2020_to_2023_matrix.csv"
    )

    report_path = (
        OUTPUT_ROOT
        / "heat_island_source_inspection.json"
    )

    all_metrics.to_csv(
        metrics_path,
        index=False,
    )

    transition_long.to_csv(
        transition_long_path,
        index=False,
    )

    transition_matrix = transition_long.pivot(
        index="source_class",
        columns="target_class",
        values="intersection_area_m2",
    ).fillna(0.0)

    transition_matrix.to_csv(
        transition_matrix_path
    )

    report_path.write_text(
        json.dumps(
            final_report,
            ensure_ascii=False,
            indent=2,
            default=python_scalar,
        ),
        encoding="utf-8",
    )

    print("=" * 88)
    print("MONTRÉAL HEAT-ISLAND SOURCE INSPECTION")
    print("=" * 88)

    for year in YEARS:
        report = reports[year]
        year_metrics = all_metrics.loc[
            all_metrics["year"] == year
        ]

        print()
        print(f"YEAR {year}")
        print("-" * 88)
        print("rows:", report["row_count"])
        print("CRS:", report["crs"])
        print("EPSG:", report["epsg"])
        print(
            "geometry types:",
            report["geometry_type_counts"],
        )
        print(
            "valid / invalid:",
            report["valid_geometry_count"],
            "/",
            report["invalid_geometry_count"],
        )
        print(
            "class values:",
            report["class_values"],
        )
        print(
            "union area m²:",
            f"{report['union_area_m2']:,.3f}",
        )
        print(
            "internal overlap area m²:",
            f"{report['internal_overlap_area_m2']:,.6f}",
        )
        print(
            "source Shape_Area max relative error:",
            report[
                "source_shape_area_max_relative_error"
            ],
        )
        print(
            "source Shape_Leng max relative error:",
            report[
                "source_shape_leng_max_relative_error"
            ],
        )
        print(
            "Shape_Area equals Shape_Leng in every row:",
            report[
                "source_shape_area_equals_shape_leng_all_rows"
            ],
        )

        print()
        print(
            year_metrics[
                [
                    "temp_class",
                    "legend",
                    "geometry_type",
                    "polygon_part_count",
                    "hole_count",
                    "vertex_count",
                    "actual_area_m2",
                    "actual_perimeter_m",
                    "source_shape_area",
                    "source_shape_leng",
                ]
            ].to_string(index=False)
        )

        if report["warnings"]:
            print()
            print("WARNINGS:")

            for warning in report["warnings"]:
                print(" -", warning)

        if report["errors"]:
            print()
            print("ERRORS:")

            for error in report["errors"]:
                print(" -", error)

    print()
    print("CROSS-YEAR COVERAGE AND TRANSITIONS")
    print("-" * 88)

    for key, value in transition_summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:,.6f}")
        else:
            print(f"{key}: {value}")

    print()
    print("TRANSITION AREA MATRIX, m²")
    print("-" * 88)
    print(transition_matrix.to_string())

    print()
    print("OUTPUTS")
    print("-" * 88)
    print(report_path)
    print(metrics_path)
    print(transition_long_path)
    print(transition_matrix_path)

    total_errors = sum(
        len(report["errors"])
        for report in reports.values()
    )

    print()
    print("fatal inspection errors:", total_errors)

    if total_errors:
        sys.exit(1)


if __name__ == "__main__":
    main()
