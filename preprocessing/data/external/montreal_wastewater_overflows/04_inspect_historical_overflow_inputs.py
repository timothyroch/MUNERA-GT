#!/usr/bin/env python3
"""
Inspect Montréal wastewater-overflow annual inputs before historical
normalization and tract-month aggregation.

This stage establishes one canonical, non-duplicated annual-file roster. The
two Excel files are retained as original-source artifacts but excluded from the
canonical manifest because the user explicitly converted them as follows:

    surverses20132015.xls  -> debordements20132015.csv
    datasurverses2016.xls -> debordements2016.csv

The script does not aggregate overflow observations. It audits:

- file presence, size, hashes, encoding and delimiters;
- declared Excel-to-CSV conversion relationships;
- schema and semantic-column compatibility;
- date coverage and expected year coverage;
- invalid/missing dates, durations and site identifiers;
- duplicate site-day records;
- annual site rosters and identifier changes;
- the benchmark's exact monthly period;
- the exact canonical annual files and month slices needed downstream.

Outputs
-------
output_dir/
    historical_overflow_input_inspection_audit.csv
    historical_overflow_file_inventory.csv
    historical_overflow_schema_audit.csv
    historical_overflow_site_roster_by_year.csv
    historical_overflow_site_identity_changes.csv
    benchmark_period_scope.csv
    canonical_historical_input_manifest.csv
    historical_overflow_inspection_summary.json
    historical_overflow_inspection_report.md

The stage is ready only when:
- every required canonical CSV is readable;
- every canonical CSV has date, site-number and duration semantics;
- each file covers its expected year(s);
- the benchmark monthly period is resolved unambiguously;
- the selected canonical files cover every benchmark month;
- no selected file overlaps another selected file for the same month.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

SCRIPT_VERSION = "4.0.0"

CONVERSION_PAIRS: dict[str, str] = {
    "surverses20132015.xls": "debordements20132015.csv",
    "datasurverses2016.xls": "debordements2016.csv",
}

EXPECTED_CANONICAL_CSV_YEARS: dict[str, tuple[int, ...]] = {
    "debordements20132015.csv": (2013, 2014, 2015),
    "debordements2016.csv": (2016,),
    "debordements2017.csv": (2017,),
    "debordements2018.csv": (2018,),
    "debordement2019.csv": (2019,),
    "debordement2020.csv": (2020,),
    "debordement_2021.csv": (2021,),
    "debordement_2022.csv": (2022,),
    "debordement_2023.csv": (2023,),
    "debordement_2024.csv": (2024,),
    "debordement_2025.csv": (2025,),
}

SEMANTIC_ALIASES: dict[str, tuple[str, ...]] = {
    "date": (
        "Date",
        "Date observation",
        "Date de l'observation",
        "Jour",
    ),
    "site_no": (
        "Site No",
        "Site No.",
        "No Site",
        "No site",
        "No ouvrage",
        "No. ouvrage",
        "Numero ouvrage",
        "Numéro ouvrage",
        "N ouvrage",
        "Ouvrage No",
        "Ouvrage",
    ),
    "site_name": (
        "Site Nom",
        "Nom site",
        "Nom du site",
        "Nom ouvrage",
        "Nom Ouvrage",
        "Ouvrage Nom",
        "Description",
    ),
    "site_id": (
        "Site Id",
        "Site ID",
        "ID ouvrage",
        "ID_ouvrage",
        "Id ouvrage",
        "Identifiant ouvrage",
    ),
    "site_omaeu": (
        "Site OMAEU",
        "OMAEU",
        "ID SOMAEU",
        "ID_SOMAEU",
        "SOMAEU",
    ),
    "duration": (
        "Surverses Durée",
        "Surverse Durée",
        "Surverses Duree",
        "Surverse Duree",
        "Durée surverse",
        "Duree surverse",
        "Durée débordement",
        "Duree debordement",
        "Durée",
        "Duree",
        "Duration",
    ),
    "context": (
        "Surverses Code contexte",
        "Surverse Code contexte",
        "Code contexte",
        "Contexte",
    ),
    "non_followed": (
        "Non suivi",
        "Non-suivi",
        "Non suivie",
        "Non suivi?",
    ),
    "valid_omaeu": (
        "OMAEU Valide",
        "OMAEU valide",
        "SOMAEU Valide",
    ),
    "precipitation_height": (
        "Précipitations Hauteur",
        "Precipitations Hauteur",
        "Hauteur précipitations",
    ),
    "precipitation_type": (
        "Précipitations Type",
        "Precipitations Type",
        "Type précipitations",
    ),
    "discharge_data": (
        "Donnée Rejet",
        "Donnee Rejet",
        "Données Rejet",
    ),
}

BENCHMARK_DATE_ALIASES = (
    "period_month",
    "period month",
    "year_month",
    "yearmonth",
    "month_start",
    "target_month",
    "date",
    "period",
    "timestamp",
    "month",
)
BENCHMARK_YEAR_ALIASES = ("year", "annee", "année")
BENCHMARK_MONTH_NUMBER_ALIASES = ("month", "month_number", "mois", "month_num")


@dataclass(frozen=True)
class AuditRow:
    section: str
    record_type: str
    source_path: str = ""
    item: str = ""
    field: str = ""
    value: Any = ""
    status: str = ""
    severity: str = ""
    details: Mapping[str, Any] | None = None

    def to_csv_row(self) -> list[str]:
        return [
            self.section,
            self.record_type,
            self.source_path,
            self.item,
            self.field,
            "" if self.value is None else str(self.value),
            self.status,
            self.severity,
            json.dumps(
                dict(self.details or {}),
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            ),
        ]


def text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def canonical_column(value: Any) -> str:
    value_text = text(value).casefold()
    replacements = {
        "é": "e",
        "è": "e",
        "ê": "e",
        "ë": "e",
        "à": "a",
        "â": "a",
        "ä": "a",
        "î": "i",
        "ï": "i",
        "ô": "o",
        "ö": "o",
        "ù": "u",
        "û": "u",
        "ü": "u",
        "ç": "c",
    }
    for source, replacement in replacements.items():
        value_text = value_text.replace(source, replacement)
    return re.sub(r"[^a-z0-9]+", "", value_text)


def canonical_site_no(value: Any) -> str:
    raw = text(value).upper().replace(" ", "")
    match = re.fullmatch(r"0*(\d+)[-_/]0*(\d+)([A-Z]+)", raw)
    if not match:
        return raw
    return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}{match.group(3)}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, rows: Iterable[Mapping[str, Any]], columns: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    column: (
                        json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
                        if isinstance(value, (dict, list, tuple, set))
                        else value
                    )
                    for column, value in row.items()
                }
            )


def write_audit(path: Path, rows: Sequence[AuditRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            [
                "section",
                "record_type",
                "source_path",
                "item",
                "field",
                "value",
                "status",
                "severity",
                "details_json",
            ]
        )
        for row in rows:
            writer.writerow(row.to_csv_row())


def read_csv_flexible(path: Path) -> tuple[pd.DataFrame, str, str]:
    encodings = ("utf-8-sig", "utf-8", "cp1252", "latin1")
    errors: list[str] = []
    for encoding in encodings:
        try:
            with path.open("r", encoding=encoding, newline="") as handle:
                sample = handle.read(65536)
            try:
                delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
            except csv.Error:
                delimiter = ","
            frame = pd.read_csv(
                path,
                dtype=str,
                encoding=encoding,
                sep=delimiter,
                keep_default_na=False,
                low_memory=False,
            )
            frame.columns = [text(column) for column in frame.columns]
            return frame, encoding, delimiter
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{encoding}: {type(exc).__name__}: {exc}")
    raise RuntimeError(f"Could not read {path}: {' | '.join(errors)}")


def resolve_semantic_columns(columns: Sequence[str]) -> dict[str, str]:
    by_key: dict[str, list[str]] = {}
    for column in columns:
        by_key.setdefault(canonical_column(column), []).append(column)

    resolved: dict[str, str] = {}
    for semantic, aliases in SEMANTIC_ALIASES.items():
        for alias in aliases:
            matches = by_key.get(canonical_column(alias), [])
            if matches:
                resolved[semantic] = matches[0]
                break
    return resolved


def parse_numeric_series(series: pd.Series) -> tuple[pd.Series, pd.Series]:
    raw = series.map(text)

    def normalize(value: str) -> str:
        compact = value.replace(" ", "")
        if "," in compact and "." not in compact:
            compact = compact.replace(",", ".")
        return compact

    normalized = raw.map(normalize)
    parsed = pd.to_numeric(normalized, errors="coerce")
    invalid = raw.ne("") & parsed.isna()
    return parsed, invalid


def parse_date_series(series: pd.Series) -> tuple[pd.Series, pd.Series, str]:
    raw = series.map(text)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    method_counts: dict[str, int] = {}

    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    )
    for date_format in formats:
        mask = raw.ne("") & parsed.isna()
        if not mask.any():
            break
        candidate = pd.to_datetime(raw.loc[mask], format=date_format, errors="coerce")
        success = candidate.notna()
        if success.any():
            parsed.loc[candidate.index[success]] = candidate.loc[success]
            method_counts[date_format] = int(success.sum())

    # Handle Excel serial dates that can survive manual XLS-to-CSV conversion.
    mask = raw.ne("") & parsed.isna()
    if mask.any():
        numeric = pd.to_numeric(raw.loc[mask], errors="coerce")
        plausible = numeric.between(30000, 60000)
        if plausible.any():
            converted = pd.to_datetime(
                numeric.loc[plausible],
                unit="D",
                origin="1899-12-30",
                errors="coerce",
            )
            parsed.loc[converted.index] = converted
            method_counts["excel_serial"] = int(converted.notna().sum())

    # Last, non-strict pass for uncommon but valid textual representations.
    mask = raw.ne("") & parsed.isna()
    if mask.any():
        try:
            candidate = pd.to_datetime(
                raw.loc[mask],
                errors="coerce",
                dayfirst=True,
                format="mixed",
            )
        except (TypeError, ValueError):
            candidate = pd.to_datetime(raw.loc[mask], errors="coerce", dayfirst=True)
        success = candidate.notna()
        if success.any():
            parsed.loc[candidate.index[success]] = candidate.loc[success]
            method_counts["mixed_dayfirst"] = int(success.sum())

    invalid = raw.ne("") & parsed.isna()
    method = "|".join(f"{key}:{value}" for key, value in method_counts.items())
    return parsed, invalid, method


def month_string(value: pd.Timestamp | None) -> str:
    if value is None or pd.isna(value):
        return ""
    return pd.Timestamp(value).to_period("M").strftime("%Y-%m")


def month_range(start: pd.Period, end: pd.Period) -> list[pd.Period]:
    return list(pd.period_range(start=start, end=end, freq="M"))


def normalize_month_values(series: pd.Series) -> pd.Series:
    parsed, _, _ = parse_date_series(series)
    return parsed.dt.to_period("M")


def read_table_columns(path: Path) -> list[str]:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        try:
            import pyarrow.parquet as pq  # type: ignore

            return list(pq.ParquetFile(path).schema.names)
        except Exception:  # noqa: BLE001
            return list(pd.read_parquet(path).columns)
    if suffix == ".csv":
        frame, _, _ = read_csv_flexible(path)
        return list(frame.columns)
    return []


def read_table_selected_columns(path: Path, columns: Sequence[str]) -> pd.DataFrame:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        return pd.read_parquet(path, columns=list(columns))
    if suffix == ".csv":
        frame, _, _ = read_csv_flexible(path)
        return frame.loc[:, list(columns)]
    raise ValueError(f"Unsupported benchmark table format: {path}")


def discover_benchmark_period(
    benchmark_root: Path | None,
    benchmark_period_table: Path | None,
    expected_month_count: int | None,
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    if benchmark_period_table is not None:
        paths = [benchmark_period_table]
    elif benchmark_root is not None:
        paths = sorted(
            [
                path
                for path in benchmark_root.rglob("*")
                if path.is_file() and path.suffix.casefold() in {".parquet", ".csv"}
            ]
        )
    else:
        return [], None

    candidates: list[dict[str, Any]] = []
    date_alias_keys = {canonical_column(value) for value in BENCHMARK_DATE_ALIASES}
    year_alias_keys = {canonical_column(value) for value in BENCHMARK_YEAR_ALIASES}
    month_alias_keys = {
        canonical_column(value) for value in BENCHMARK_MONTH_NUMBER_ALIASES
    }

    for path in paths:
        try:
            columns = read_table_columns(path)
        except Exception as exc:  # noqa: BLE001
            candidates.append(
                {
                    "source_path": str(path),
                    "candidate_kind": "read_error",
                    "columns": "",
                    "month_count": "",
                    "min_month": "",
                    "max_month": "",
                    "selected": False,
                    "status": "error",
                    "details": f"{type(exc).__name__}: {exc}",
                }
            )
            continue

        by_key = {canonical_column(column): column for column in columns}

        for key, column in by_key.items():
            if key not in date_alias_keys:
                continue
            try:
                frame = read_table_selected_columns(path, [column])
                months = normalize_month_values(frame[column]).dropna()
                unique_months = sorted(months.unique())
                if not unique_months:
                    continue
                candidates.append(
                    {
                        "source_path": str(path),
                        "candidate_kind": "single_date_column",
                        "columns": column,
                        "month_count": len(unique_months),
                        "min_month": str(unique_months[0]),
                        "max_month": str(unique_months[-1]),
                        "selected": False,
                        "status": "candidate",
                        "details": "",
                    }
                )
            except Exception as exc:  # noqa: BLE001
                candidates.append(
                    {
                        "source_path": str(path),
                        "candidate_kind": "single_date_column_error",
                        "columns": column,
                        "month_count": "",
                        "min_month": "",
                        "max_month": "",
                        "selected": False,
                        "status": "error",
                        "details": f"{type(exc).__name__}: {exc}",
                    }
                )

        year_columns = [column for key, column in by_key.items() if key in year_alias_keys]
        month_columns = [column for key, column in by_key.items() if key in month_alias_keys]
        for year_column in year_columns:
            for month_column in month_columns:
                if year_column == month_column:
                    continue
                try:
                    frame = read_table_selected_columns(path, [year_column, month_column])
                    years = pd.to_numeric(frame[year_column], errors="coerce")
                    month_numbers = pd.to_numeric(frame[month_column], errors="coerce")
                    valid = years.between(1900, 2200) & month_numbers.between(1, 12)
                    if not valid.any():
                        continue
                    combined = pd.to_datetime(
                        {
                            "year": years.loc[valid].astype(int),
                            "month": month_numbers.loc[valid].astype(int),
                            "day": 1,
                        },
                        errors="coerce",
                    ).dt.to_period("M")
                    unique_months = sorted(combined.dropna().unique())
                    if not unique_months:
                        continue
                    candidates.append(
                        {
                            "source_path": str(path),
                            "candidate_kind": "year_month_columns",
                            "columns": f"{year_column}|{month_column}",
                            "month_count": len(unique_months),
                            "min_month": str(unique_months[0]),
                            "max_month": str(unique_months[-1]),
                            "selected": False,
                            "status": "candidate",
                            "details": "",
                        }
                    )
                except Exception as exc:  # noqa: BLE001
                    candidates.append(
                        {
                            "source_path": str(path),
                            "candidate_kind": "year_month_columns_error",
                            "columns": f"{year_column}|{month_column}",
                            "month_count": "",
                            "min_month": "",
                            "max_month": "",
                            "selected": False,
                            "status": "error",
                            "details": f"{type(exc).__name__}: {exc}",
                        }
                    )

    valid_candidates = [
        row
        for row in candidates
        if row["status"] == "candidate"
        and isinstance(row["month_count"], int)
        and row["month_count"] > 0
    ]
    if expected_month_count is not None:
        exact = [
            row for row in valid_candidates if row["month_count"] == expected_month_count
        ]
    else:
        exact = valid_candidates

    selected: dict[str, Any] | None = None
    if exact:
        scopes = {
            (row["min_month"], row["max_month"], row["month_count"]) for row in exact
        }
        if len(scopes) == 1:
            # Prefer a dedicated period/date column over a year/month pair, and
            # prefer parquet over CSV when equivalent.
            selected = sorted(
                exact,
                key=lambda row: (
                    0 if row["candidate_kind"] == "single_date_column" else 1,
                    0 if str(row["source_path"]).casefold().endswith(".parquet") else 1,
                    len(str(row["source_path"])),
                    str(row["source_path"]),
                ),
            )[0].copy()
            for row in candidates:
                if (
                    row["source_path"] == selected["source_path"]
                    and row["candidate_kind"] == selected["candidate_kind"]
                    and row["columns"] == selected["columns"]
                ):
                    row["selected"] = True
                    row["status"] = "selected"
                    break

    return candidates, selected


def inspect_annual_csv(
    path: Path,
    expected_years: tuple[int, ...],
) -> tuple[
    dict[str, Any],
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[dict[str, Any]],
]:
    frame, encoding, delimiter = read_csv_flexible(path)
    resolved = resolve_semantic_columns(list(frame.columns))

    inventory: dict[str, Any] = {
        "filename": path.name,
        "source_path": str(path),
        "file_role": "canonical_csv",
        "original_source_file": next(
            (
                original
                for original, converted in CONVERSION_PAIRS.items()
                if converted == path.name
            ),
            "",
        ),
        "conversion_relationship": (
            "declared_csv_conversion"
            if path.name in set(CONVERSION_PAIRS.values())
            else "native_csv_resource"
        ),
        "size_bytes": path.stat().st_size,
        "sha256": sha256_file(path),
        "encoding": encoding,
        "delimiter": repr(delimiter),
        "row_count": len(frame),
        "column_count": len(frame.columns),
        "columns": "|".join(frame.columns),
        "expected_years": "|".join(str(year) for year in expected_years),
        "read_status": "pass",
    }

    schema_rows: list[dict[str, Any]] = []
    for semantic in SEMANTIC_ALIASES:
        required = semantic in {"date", "site_no", "duration"}
        resolved_column = resolved.get(semantic, "")
        schema_rows.append(
            {
                "filename": path.name,
                "source_path": str(path),
                "semantic_field": semantic,
                "required": required,
                "resolved_column": resolved_column,
                "status": "pass" if resolved_column or not required else "error",
                "details": "",
            }
        )

    required_missing = [
        semantic for semantic in ("date", "site_no", "duration") if semantic not in resolved
    ]
    if required_missing:
        inventory.update(
            {
                "min_date": "",
                "max_date": "",
                "observed_years": "",
                "date_parse_method": "",
                "invalid_date_count": "",
                "missing_date_count": "",
                "invalid_duration_count": "",
                "missing_duration_count": "",
                "negative_duration_count": "",
                "duplicate_site_day_count": "",
                "full_row_duplicate_count": int(frame.duplicated().sum()),
                "unique_site_count": "",
                "schema_status": "error",
                "coverage_status": "not_evaluated",
                "details": f"Missing required semantics: {required_missing}",
            }
        )
        return inventory, schema_rows, [], []

    date_column = resolved["date"]
    site_no_column = resolved["site_no"]
    duration_column = resolved["duration"]

    parsed_dates, invalid_dates, date_method = parse_date_series(frame[date_column])
    durations, invalid_durations = parse_numeric_series(frame[duration_column])
    site_numbers = frame[site_no_column].map(canonical_site_no)

    missing_dates = frame[date_column].map(text).eq("")
    missing_durations = frame[duration_column].map(text).eq("")
    missing_site_numbers = site_numbers.eq("")
    negative_durations = durations.lt(0).fillna(False)

    valid_date_mask = parsed_dates.notna()
    observed_years = sorted(parsed_dates.loc[valid_date_mask].dt.year.unique().tolist())
    min_date = parsed_dates.min()
    max_date = parsed_dates.max()

    site_day = pd.DataFrame(
        {
            "site_no": site_numbers,
            "date": parsed_dates.dt.strftime("%Y-%m-%d"),
        }
    )
    duplicate_site_day = (
        site_day["site_no"].ne("")
        & site_day["date"].notna()
        & site_day.duplicated(["site_no", "date"], keep=False)
    )

    coverage_status = (
        "pass"
        if tuple(observed_years) == tuple(expected_years)
        else "error"
    )

    inventory.update(
        {
            "min_date": "" if pd.isna(min_date) else min_date.strftime("%Y-%m-%d"),
            "max_date": "" if pd.isna(max_date) else max_date.strftime("%Y-%m-%d"),
            "observed_years": "|".join(str(year) for year in observed_years),
            "date_parse_method": date_method,
            "invalid_date_count": int(invalid_dates.sum()),
            "missing_date_count": int(missing_dates.sum()),
            "invalid_duration_count": int(invalid_durations.sum()),
            "missing_duration_count": int(missing_durations.sum()),
            "negative_duration_count": int(negative_durations.sum()),
            "missing_site_no_count": int(missing_site_numbers.sum()),
            "duplicate_site_day_count": int(duplicate_site_day.sum()),
            "full_row_duplicate_count": int(frame.duplicated().sum()),
            "unique_site_count": int(site_numbers.loc[site_numbers.ne("")].nunique()),
            "schema_status": "pass",
            "coverage_status": coverage_status,
            "details": (
                ""
                if coverage_status == "pass"
                else f"Expected years {expected_years}; observed {tuple(observed_years)}"
            ),
        }
    )

    normalized = pd.DataFrame(
        {
            "source_filename": path.name,
            "date": parsed_dates,
            "year": parsed_dates.dt.year.astype("Int64"),
            "month": parsed_dates.dt.to_period("M").astype(str),
            "site_no": site_numbers,
            "site_name": (
                frame[resolved["site_name"]].map(text)
                if "site_name" in resolved
                else ""
            ),
            "site_id": (
                frame[resolved["site_id"]].map(text)
                if "site_id" in resolved
                else ""
            ),
            "site_omaeu": (
                frame[resolved["site_omaeu"]].map(text)
                if "site_omaeu" in resolved
                else ""
            ),
            "duration_minutes": durations,
            "context": (
                frame[resolved["context"]].map(text)
                if "context" in resolved
                else ""
            ),
            "non_followed": (
                frame[resolved["non_followed"]].map(text)
                if "non_followed" in resolved
                else ""
            ),
        }
    )

    roster_rows: list[dict[str, Any]] = []
    valid_roster = normalized.loc[
        normalized["year"].notna() & normalized["site_no"].ne("")
    ].copy()
    if not valid_roster.empty:
        group_columns = ["source_filename", "year", "site_no"]
        for keys, group in valid_roster.groupby(group_columns, dropna=False, sort=True):
            source_filename, year, site_no = keys
            positive = group["duration_minutes"].gt(0).fillna(False)
            roster_rows.append(
                {
                    "source_filename": source_filename,
                    "year": int(year),
                    "site_no": site_no,
                    "site_names": "|".join(
                        sorted({value for value in group["site_name"] if text(value)})
                    ),
                    "site_ids": "|".join(
                        sorted({value for value in group["site_id"] if text(value)})
                    ),
                    "site_omaeu_values": "|".join(
                        sorted({value for value in group["site_omaeu"] if text(value)})
                    ),
                    "row_count": len(group),
                    "observation_date_count": int(group["date"].nunique()),
                    "min_date": group["date"].min().strftime("%Y-%m-%d"),
                    "max_date": group["date"].max().strftime("%Y-%m-%d"),
                    "positive_duration_day_count": int(positive.sum()),
                    "total_overflow_duration_minutes": float(
                        group["duration_minutes"].fillna(0).sum()
                    ),
                    "non_followed_row_count": int(
                        group["non_followed"]
                        .map(lambda value: text(value).casefold() not in {"", "0", "non", "false"})
                        .sum()
                    ),
                }
            )

    normalized_rows = normalized.to_dict(orient="records")
    return inventory, schema_rows, roster_rows, normalized_rows


def build_identity_changes(roster: pd.DataFrame) -> list[dict[str, Any]]:
    if roster.empty:
        return []

    changes: list[dict[str, Any]] = []
    for site_no, group in roster.groupby("site_no", sort=True):
        names = sorted(
            {
                token
                for value in group["site_names"].map(text)
                for token in value.split("|")
                if token
            }
        )
        ids = sorted(
            {
                token
                for value in group["site_ids"].map(text)
                for token in value.split("|")
                if token
            }
        )
        omaeu = sorted(
            {
                token
                for value in group["site_omaeu_values"].map(text)
                for token in value.split("|")
                if token
            }
        )
        years = sorted(int(value) for value in group["year"].dropna().unique())
        if len(names) > 1 or len(ids) > 1 or len(omaeu) > 1:
            changes.append(
                {
                    "identity_type": "site_no_history",
                    "identity_value": site_no,
                    "years": "|".join(str(year) for year in years),
                    "site_numbers": site_no,
                    "site_names": "|".join(names),
                    "site_ids": "|".join(ids),
                    "site_omaeu_values": "|".join(omaeu),
                    "status": "review",
                    "details": "At least one identity attribute changes across years.",
                }
            )

    # Composite internal identity mapped to multiple public Site No values.
    expanded: list[dict[str, Any]] = []
    for _, row in roster.iterrows():
        ids = [value for value in text(row["site_ids"]).split("|") if value]
        omaeu_values = [
            value for value in text(row["site_omaeu_values"]).split("|") if value
        ]
        for omaeu in omaeu_values:
            for site_id in ids:
                expanded.append(
                    {
                        "composite_identity": f"{omaeu}|{site_id}",
                        "site_no": row["site_no"],
                        "year": row["year"],
                    }
                )
    if expanded:
        expanded_frame = pd.DataFrame(expanded)
        for identity, group in expanded_frame.groupby("composite_identity", sort=True):
            site_numbers = sorted(group["site_no"].unique())
            if len(site_numbers) > 1:
                changes.append(
                    {
                        "identity_type": "composite_internal_id_history",
                        "identity_value": identity,
                        "years": "|".join(
                            str(int(year)) for year in sorted(group["year"].unique())
                        ),
                        "site_numbers": "|".join(site_numbers),
                        "site_names": "",
                        "site_ids": identity.split("|", 1)[1],
                        "site_omaeu_values": identity.split("|", 1)[0],
                        "status": "review",
                        "details": "One internal composite identity maps to multiple Site No values.",
                    }
                )

    return changes


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect historical Montréal wastewater-overflow annual inputs."
    )
    parser.add_argument(
        "--annual-dir",
        type=Path,
        required=True,
        help="Directory containing the 2013-2025 annual overflow files.",
    )
    parser.add_argument(
        "--benchmark-root",
        type=Path,
        default=None,
        help=(
            "Benchmark output root searched recursively for a table containing "
            "the benchmark month sequence."
        ),
    )
    parser.add_argument(
        "--benchmark-period-table",
        type=Path,
        default=None,
        help="Optional explicit CSV/Parquet table containing the benchmark period.",
    )
    parser.add_argument(
        "--benchmark-start-month",
        type=str,
        default=None,
        help="Manual benchmark start month YYYY-MM; must be paired with end month.",
    )
    parser.add_argument(
        "--benchmark-end-month",
        type=str,
        default=None,
        help="Manual benchmark end month YYYY-MM; must be paired with start month.",
    )
    parser.add_argument(
        "--expected-benchmark-month-count",
        type=int,
        default=53,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--allow-unexpected-files",
        action="store_true",
        help="Do not block readiness when extra CSV/XLS files are present.",
    )
    args = parser.parse_args()

    print(f"Running historical overflow input inspection v{SCRIPT_VERSION}")

    if not args.annual_dir.is_dir():
        raise FileNotFoundError(f"Annual directory not found: {args.annual_dir}")
    if args.benchmark_period_table is not None and not args.benchmark_period_table.is_file():
        raise FileNotFoundError(
            f"Benchmark period table not found: {args.benchmark_period_table}"
        )
    if args.benchmark_root is not None and not args.benchmark_root.is_dir():
        raise FileNotFoundError(f"Benchmark root not found: {args.benchmark_root}")
    if bool(args.benchmark_start_month) != bool(args.benchmark_end_month):
        parser.error(
            "--benchmark-start-month and --benchmark-end-month must be provided together."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    audit: list[AuditRow] = [
        AuditRow(
            "run",
            "script_metadata",
            item="historical_overflow_input_inspection",
            field="script_version",
            value=SCRIPT_VERSION,
        ),
        AuditRow(
            "run",
            "script_metadata",
            item="historical_overflow_input_inspection",
            field="declared_conversion_pairs",
            value="|".join(
                f"{original}->{converted}"
                for original, converted in CONVERSION_PAIRS.items()
            ),
        ),
    ]

    actual_files = sorted(
        [
            path
            for path in args.annual_dir.iterdir()
            if path.is_file() and path.suffix.casefold() in {".csv", ".xls", ".xlsx"}
        ],
        key=lambda path: path.name.casefold(),
    )
    actual_names = {path.name for path in actual_files}
    expected_names = set(EXPECTED_CANONICAL_CSV_YEARS) | set(CONVERSION_PAIRS)

    missing_expected = sorted(expected_names - actual_names)
    unexpected = sorted(actual_names - expected_names)

    audit.append(
        AuditRow(
            "files",
            "summary",
            source_path=str(args.annual_dir),
            item="annual_directory",
            field="recognized_file_count",
            value=len(actual_files),
            status="pass" if not missing_expected else "blocked",
            severity="" if not missing_expected else "error",
            details={
                "missing_expected": missing_expected,
                "unexpected": unexpected,
            },
        )
    )

    file_inventory: list[dict[str, Any]] = []
    schema_rows: list[dict[str, Any]] = []
    roster_rows: list[dict[str, Any]] = []
    normalized_rows_by_file: dict[str, list[dict[str, Any]]] = {}

    # Record the two original XLS resources without counting them as canonical
    # processing inputs.
    for original_name, converted_name in CONVERSION_PAIRS.items():
        original_path = args.annual_dir / original_name
        converted_path = args.annual_dir / converted_name
        if original_path.exists():
            file_inventory.append(
                {
                    "filename": original_name,
                    "source_path": str(original_path),
                    "file_role": "original_xls_superseded_by_csv",
                    "original_source_file": "",
                    "conversion_relationship": f"superseded_by:{converted_name}",
                    "size_bytes": original_path.stat().st_size,
                    "sha256": sha256_file(original_path),
                    "encoding": "binary_xls",
                    "delimiter": "",
                    "row_count": "",
                    "column_count": "",
                    "columns": "",
                    "expected_years": "|".join(
                        str(year)
                        for year in EXPECTED_CANONICAL_CSV_YEARS[converted_name]
                    ),
                    "read_status": "metadata_only",
                    "min_date": "",
                    "max_date": "",
                    "observed_years": "",
                    "date_parse_method": "",
                    "invalid_date_count": "",
                    "missing_date_count": "",
                    "invalid_duration_count": "",
                    "missing_duration_count": "",
                    "negative_duration_count": "",
                    "missing_site_no_count": "",
                    "duplicate_site_day_count": "",
                    "full_row_duplicate_count": "",
                    "unique_site_count": "",
                    "schema_status": "not_applicable",
                    "coverage_status": (
                        "pass" if converted_path.exists() else "error"
                    ),
                    "details": (
                        f"Canonical processing input is {converted_name}; "
                        "original retained for provenance and excluded to prevent duplication."
                    ),
                }
            )
        else:
            audit.append(
                AuditRow(
                    "files",
                    "conversion_pair",
                    source_path=str(original_path),
                    item=original_name,
                    field="original_file_present",
                    value=False,
                    status="blocked",
                    severity="error",
                    details={"declared_conversion": converted_name},
                )
            )

        audit.append(
            AuditRow(
                "files",
                "conversion_pair",
                source_path=str(converted_path),
                item=converted_name,
                field="canonical_conversion_present",
                value=converted_path.exists(),
                status="pass" if converted_path.exists() else "blocked",
                severity="" if converted_path.exists() else "error",
                details={"original_xls": original_name},
            )
        )

    canonical_errors: list[str] = []
    for filename, expected_years in EXPECTED_CANONICAL_CSV_YEARS.items():
        path = args.annual_dir / filename
        if not path.exists():
            canonical_errors.append(f"missing:{filename}")
            continue
        try:
            inventory, file_schema, file_roster, normalized = inspect_annual_csv(
                path, expected_years
            )
            file_inventory.append(inventory)
            schema_rows.extend(file_schema)
            roster_rows.extend(file_roster)
            normalized_rows_by_file[filename] = normalized

            status = (
                "pass"
                if inventory["schema_status"] == "pass"
                and inventory["coverage_status"] == "pass"
                and int(inventory.get("invalid_date_count", 0) or 0) == 0
                and int(inventory.get("invalid_duration_count", 0) or 0) == 0
                and int(inventory.get("negative_duration_count", 0) or 0) == 0
            else "blocked"
            )
            if status != "pass":
                canonical_errors.append(f"audit_failed:{filename}")

            audit.append(
                AuditRow(
                    "annual_file",
                    "inspection",
                    source_path=str(path),
                    item=filename,
                    field="input_quality",
                    value=status,
                    status=status,
                    severity="" if status == "pass" else "error",
                    details={
                        "expected_years": expected_years,
                        "observed_years": inventory.get("observed_years", ""),
                        "invalid_date_count": inventory.get("invalid_date_count", ""),
                        "invalid_duration_count": inventory.get(
                            "invalid_duration_count", ""
                        ),
                        "negative_duration_count": inventory.get(
                            "negative_duration_count", ""
                        ),
                        "duplicate_site_day_count": inventory.get(
                            "duplicate_site_day_count", ""
                        ),
                    },
                )
            )
        except Exception as exc:  # noqa: BLE001
            canonical_errors.append(f"read_error:{filename}")
            file_inventory.append(
                {
                    "filename": filename,
                    "source_path": str(path),
                    "file_role": "canonical_csv",
                    "original_source_file": "",
                    "conversion_relationship": "",
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "encoding": "",
                    "delimiter": "",
                    "row_count": "",
                    "column_count": "",
                    "columns": "",
                    "expected_years": "|".join(str(year) for year in expected_years),
                    "read_status": "error",
                    "min_date": "",
                    "max_date": "",
                    "observed_years": "",
                    "date_parse_method": "",
                    "invalid_date_count": "",
                    "missing_date_count": "",
                    "invalid_duration_count": "",
                    "missing_duration_count": "",
                    "negative_duration_count": "",
                    "missing_site_no_count": "",
                    "duplicate_site_day_count": "",
                    "full_row_duplicate_count": "",
                    "unique_site_count": "",
                    "schema_status": "error",
                    "coverage_status": "not_evaluated",
                    "details": f"{type(exc).__name__}: {exc}",
                }
            )
            audit.append(
                AuditRow(
                    "annual_file",
                    "inspection",
                    source_path=str(path),
                    item=filename,
                    field="input_quality",
                    value="read_error",
                    status="blocked",
                    severity="error",
                    details={"error": f"{type(exc).__name__}: {exc}"},
                )
            )

    # Unexpected files are inventory-visible, but never silently added to the
    # canonical manifest.
    for name in unexpected:
        path = args.annual_dir / name
        file_inventory.append(
            {
                "filename": name,
                "source_path": str(path),
                "file_role": "unexpected_unselected_file",
                "original_source_file": "",
                "conversion_relationship": "",
                "size_bytes": path.stat().st_size,
                "sha256": sha256_file(path),
                "encoding": "",
                "delimiter": "",
                "row_count": "",
                "column_count": "",
                "columns": "",
                "expected_years": "",
                "read_status": "not_selected",
                "min_date": "",
                "max_date": "",
                "observed_years": "",
                "date_parse_method": "",
                "invalid_date_count": "",
                "missing_date_count": "",
                "invalid_duration_count": "",
                "missing_duration_count": "",
                "negative_duration_count": "",
                "missing_site_no_count": "",
                "duplicate_site_day_count": "",
                "full_row_duplicate_count": "",
                "unique_site_count": "",
                "schema_status": "not_evaluated",
                "coverage_status": "not_evaluated",
                "details": "Unexpected file; excluded from canonical manifest.",
            }
        )

    roster_frame = pd.DataFrame(roster_rows)
    identity_changes = build_identity_changes(roster_frame)

    benchmark_candidates: list[dict[str, Any]] = []
    selected_benchmark: dict[str, Any] | None = None

    if args.benchmark_start_month and args.benchmark_end_month:
        start_period = pd.Period(args.benchmark_start_month, freq="M")
        end_period = pd.Period(args.benchmark_end_month, freq="M")
        manual_count = len(month_range(start_period, end_period))
        selected_benchmark = {
            "source_path": "manual_cli_scope",
            "candidate_kind": "manual_cli_scope",
            "columns": "",
            "month_count": manual_count,
            "min_month": str(start_period),
            "max_month": str(end_period),
            "selected": True,
            "status": "selected",
            "details": "",
        }
        benchmark_candidates.append(selected_benchmark.copy())
    else:
        benchmark_candidates, selected_benchmark = discover_benchmark_period(
            args.benchmark_root,
            args.benchmark_period_table,
            args.expected_benchmark_month_count,
        )

    if selected_benchmark is None:
        audit.append(
            AuditRow(
                "benchmark",
                "period_scope",
                source_path=str(args.benchmark_period_table or args.benchmark_root or ""),
                item="benchmark_months",
                field="resolved",
                value=False,
                status="blocked",
                severity="error",
                details={
                    "expected_month_count": args.expected_benchmark_month_count,
                    "candidate_count": len(
                        [
                            row
                            for row in benchmark_candidates
                            if row.get("status") in {"candidate", "selected"}
                        ]
                    ),
                },
            )
        )
    else:
        audit.append(
            AuditRow(
                "benchmark",
                "period_scope",
                source_path=str(selected_benchmark["source_path"]),
                item="benchmark_months",
                field="resolved",
                value=True,
                status="pass",
                details={
                    "min_month": selected_benchmark["min_month"],
                    "max_month": selected_benchmark["max_month"],
                    "month_count": selected_benchmark["month_count"],
                    "columns": selected_benchmark["columns"],
                },
            )
        )

    manifest_rows: list[dict[str, Any]] = []
    month_coverage: dict[str, list[str]] = {}
    if selected_benchmark is not None:
        benchmark_start = pd.Period(selected_benchmark["min_month"], freq="M")
        benchmark_end = pd.Period(selected_benchmark["max_month"], freq="M")
        benchmark_months = month_range(benchmark_start, benchmark_end)

        inventory_by_name = {
            row["filename"]: row
            for row in file_inventory
            if row.get("file_role") == "canonical_csv"
        }

        for sequence, (filename, expected_years) in enumerate(
            EXPECTED_CANONICAL_CSV_YEARS.items(),
            start=1,
        ):
            file_start = pd.Period(f"{min(expected_years)}-01", freq="M")
            file_end = pd.Period(f"{max(expected_years)}-12", freq="M")
            use_start = max(benchmark_start, file_start)
            use_end = min(benchmark_end, file_end)
            overlaps = use_start <= use_end
            selected_months = month_range(use_start, use_end) if overlaps else []

            inventory = inventory_by_name.get(filename, {})
            selected = overlaps and inventory.get("read_status") == "pass"
            row = {
                "sequence": sequence,
                "filename": filename,
                "source_path": str(args.annual_dir / filename),
                "selected": selected,
                "selection_reason": (
                    "overlaps_benchmark_period"
                    if overlaps
                    else "outside_benchmark_period"
                ),
                "expected_years": "|".join(str(year) for year in expected_years),
                "available_min_date": inventory.get("min_date", ""),
                "available_max_date": inventory.get("max_date", ""),
                "use_start_month": str(use_start) if overlaps else "",
                "use_end_month": str(use_end) if overlaps else "",
                "selected_month_count": len(selected_months),
                "exclude_original_file": next(
                    (
                        original
                        for original, converted in CONVERSION_PAIRS.items()
                        if converted == filename
                    ),
                    "",
                ),
                "sha256": inventory.get("sha256", ""),
                "status": (
                    "pass"
                    if (not overlaps or selected)
                    else "error"
                ),
                "details": (
                    ""
                    if (not overlaps or selected)
                    else "File overlaps benchmark but did not pass input inspection."
                ),
            }
            manifest_rows.append(row)
            if selected:
                for month in selected_months:
                    month_coverage.setdefault(str(month), []).append(filename)

        expected_month_strings = {str(month) for month in benchmark_months}
        observed_month_strings = set(month_coverage)
        missing_months = sorted(expected_month_strings - observed_month_strings)
        overlapping_months = {
            month: files for month, files in month_coverage.items() if len(files) > 1
        }

        audit.append(
            AuditRow(
                "manifest",
                "coverage",
                item="benchmark_months",
                field="missing_month_count",
                value=len(missing_months),
                status="pass" if not missing_months else "blocked",
                severity="" if not missing_months else "error",
                details={"months": missing_months},
            )
        )
        audit.append(
            AuditRow(
                "manifest",
                "coverage",
                item="benchmark_months",
                field="overlapping_month_count",
                value=len(overlapping_months),
                status="pass" if not overlapping_months else "blocked",
                severity="" if not overlapping_months else "error",
                details={"months": overlapping_months},
            )
        )
    else:
        missing_months = []
        overlapping_months = {}

    file_inventory_columns = [
        "filename",
        "source_path",
        "file_role",
        "original_source_file",
        "conversion_relationship",
        "size_bytes",
        "sha256",
        "encoding",
        "delimiter",
        "row_count",
        "column_count",
        "columns",
        "expected_years",
        "read_status",
        "min_date",
        "max_date",
        "observed_years",
        "date_parse_method",
        "invalid_date_count",
        "missing_date_count",
        "invalid_duration_count",
        "missing_duration_count",
        "negative_duration_count",
        "missing_site_no_count",
        "duplicate_site_day_count",
        "full_row_duplicate_count",
        "unique_site_count",
        "schema_status",
        "coverage_status",
        "details",
    ]
    schema_columns = [
        "filename",
        "source_path",
        "semantic_field",
        "required",
        "resolved_column",
        "status",
        "details",
    ]
    roster_columns = [
        "source_filename",
        "year",
        "site_no",
        "site_names",
        "site_ids",
        "site_omaeu_values",
        "row_count",
        "observation_date_count",
        "min_date",
        "max_date",
        "positive_duration_day_count",
        "total_overflow_duration_minutes",
        "non_followed_row_count",
    ]
    identity_columns = [
        "identity_type",
        "identity_value",
        "years",
        "site_numbers",
        "site_names",
        "site_ids",
        "site_omaeu_values",
        "status",
        "details",
    ]
    benchmark_columns = [
        "source_path",
        "candidate_kind",
        "columns",
        "month_count",
        "min_month",
        "max_month",
        "selected",
        "status",
        "details",
    ]
    manifest_columns = [
        "sequence",
        "filename",
        "source_path",
        "selected",
        "selection_reason",
        "expected_years",
        "available_min_date",
        "available_max_date",
        "use_start_month",
        "use_end_month",
        "selected_month_count",
        "exclude_original_file",
        "sha256",
        "status",
        "details",
    ]

    write_csv(
        args.output_dir / "historical_overflow_file_inventory.csv",
        file_inventory,
        file_inventory_columns,
    )
    write_csv(
        args.output_dir / "historical_overflow_schema_audit.csv",
        schema_rows,
        schema_columns,
    )
    write_csv(
        args.output_dir / "historical_overflow_site_roster_by_year.csv",
        roster_rows,
        roster_columns,
    )
    write_csv(
        args.output_dir / "historical_overflow_site_identity_changes.csv",
        identity_changes,
        identity_columns,
    )
    write_csv(
        args.output_dir / "benchmark_period_scope.csv",
        benchmark_candidates,
        benchmark_columns,
    )
    write_csv(
        args.output_dir / "canonical_historical_input_manifest.csv",
        manifest_rows,
        manifest_columns,
    )

    blocking_conditions = {
        "missing_expected_files": missing_expected,
        "unexpected_files": (
            [] if args.allow_unexpected_files else unexpected
        ),
        "canonical_file_errors": canonical_errors,
        "benchmark_period_unresolved": selected_benchmark is None,
        "missing_benchmark_months": missing_months,
        "overlapping_benchmark_months": overlapping_months,
    }
    ready = not any(bool(value) for value in blocking_conditions.values())

    audit.append(
        AuditRow(
            "conclusion",
            "readiness",
            item="historical_overflow_normalization",
            field="ready_for_historical_normalization",
            value=ready,
            status="pass" if ready else "blocked",
            severity="" if ready else "error",
            details=blocking_conditions,
        )
    )

    audit_path = (
        args.output_dir / "historical_overflow_input_inspection_audit.csv"
    )
    write_audit(audit_path, audit)

    selected_files = [
        row["filename"] for row in manifest_rows if bool(row.get("selected"))
    ]
    summary = {
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "annual_directory": str(args.annual_dir),
        "declared_conversion_pairs": CONVERSION_PAIRS,
        "canonical_csv_count": len(EXPECTED_CANONICAL_CSV_YEARS),
        "canonical_csv_errors": canonical_errors,
        "benchmark_scope": selected_benchmark,
        "selected_canonical_files": selected_files,
        "ready_for_historical_normalization": ready,
        "blocking_conditions": blocking_conditions,
    }
    (args.output_dir / "historical_overflow_inspection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )

    report_lines = [
        "# Historical wastewater-overflow input inspection",
        "",
        f"- Script version: `{SCRIPT_VERSION}`",
        f"- Annual files found: **{len(actual_files)}**",
        f"- Canonical CSV inputs expected: **{len(EXPECTED_CANONICAL_CSV_YEARS)}**",
        (
            f"- Benchmark period: **{selected_benchmark['min_month']} to "
            f"{selected_benchmark['max_month']} "
            f"({selected_benchmark['month_count']} months)**"
            if selected_benchmark is not None
            else "- Benchmark period: **unresolved**"
        ),
        f"- Selected canonical files: **{len(selected_files)}**",
        f"- Ready for historical normalization: **{ready}**",
        "",
        "## Declared conversion pairs",
        "",
        "- `surverses20132015.xls` → `debordements20132015.csv`",
        "- `datasurverses2016.xls` → `debordements2016.csv`",
        "",
        "The two XLS originals are preserved for provenance and excluded from the "
        "canonical manifest to prevent double counting.",
        "",
        "## Selected files",
        "",
    ]
    report_lines.extend(f"- `{filename}`" for filename in selected_files)
    if not selected_files:
        report_lines.append("- None")
    report_lines.extend(
        [
            "",
            "## Blocking conditions",
            "",
            "```json",
            json.dumps(blocking_conditions, ensure_ascii=False, indent=2, default=str),
            "```",
            "",
        ]
    )
    (args.output_dir / "historical_overflow_inspection_report.md").write_text(
        "\n".join(report_lines),
        encoding="utf-8",
    )

    print(f"Wrote audit: {audit_path}")
    print(
        "Ready for historical normalization: "
        f"{'YES' if ready else 'NO'}"
    )
    if selected_benchmark is not None:
        print(
            "Benchmark period: "
            f"{selected_benchmark['min_month']} -> "
            f"{selected_benchmark['max_month']} "
            f"({selected_benchmark['month_count']} months)"
        )
    print(f"Selected canonical files: {selected_files}")

    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
