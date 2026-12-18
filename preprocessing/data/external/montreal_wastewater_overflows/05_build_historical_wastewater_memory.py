#!/usr/bin/env python3
"""
Build model-ready historical Montréal wastewater-overflow memory.

This is the production stage for the wastewater-overflow source. It uses the
CSV inputs only:

    surverses20132015.xls  -> debordements20132015.csv
    datasurverses2016.xls -> debordements2016.csv

The XLS files are provenance backups and are never read by this script.

The pipeline:
1. reads and normalizes 2013-2025 daily observations;
2. handles the legacy 2013-2016 multi-sheet-to-CSV layout, including ragged
   rows produced during conversion;
3. removes repeated headers/footers and records every rejected row;
4. reconciles historical sites to the resolved site-to-tract crosswalk;
5. preserves unresolved observations instead of guessing locations;
6. aggregates resolved observations to tract x month;
7. constructs a complete 540-tract x 156-month memory panel from
   2013-01 through 2025-12;
8. distinguishes unavailable months from observed zero-overflow months.

Main outputs
------------
output_dir/
    wastewater_overflow_daily_2013_2025.parquet
    historical_site_to_tract_resolution.csv
    unresolved_historical_sites.csv
    rejected_historical_rows.csv
    tract_month_wastewater_memory_2013_2025.parquet
    tract_month_wastewater_memory_2013_2025.csv
    historical_wastewater_memory_build_audit.json
    historical_wastewater_memory_build_report.md

Important semantics
-------------------
For an available month, a tract without a recorded overflow receives zeros for
overflow measurements. For an unavailable month, those measurements remain
missing and ``overflow_data_available`` is 0.

The output is sequence-ready. A model loader must still enforce a strict
history cutoff so that a node at month t only receives months strictly before t.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

SCRIPT_VERSION = "5.0.0"
OFFICIAL_DATASET_URL = "https://donnees.montreal.ca/dataset/debordement"

ANNUAL_FILES: tuple[tuple[str, tuple[int, ...], str], ...] = (
    ("debordements20132015.csv", (2013, 2014, 2015), "legacy"),
    ("debordements2016.csv", (2016,), "legacy"),
    ("debordements2017.csv", (2017,), "modern"),
    ("debordements2018.csv", (2018,), "modern"),
    ("debordement2019.csv", (2019,), "modern"),
    ("debordement2020.csv", (2020,), "modern"),
    ("debordement_2021.csv", (2021,), "modern"),
    ("debordement_2022.csv", (2022,), "modern"),
    ("debordement_2023.csv", (2023,), "modern"),
    ("debordement_2024.csv", (2024,), "modern"),
    ("debordement_2025.csv", (2025,), "modern"),
)

MODERN_ALIASES: dict[str, tuple[str, ...]] = {
    "omaeu_valid": ("OMAEU Valide", "SOMAEU Valide"),
    "site_omaeu": ("Site OMAEU", "ID SOMAEU", "ID_SOMAEU"),
    "site_sector": ("Site Secteur", "Secteur", "SUIV"),
    "site_id": ("Site Id", "Site ID", "ID ouvrage", "ID_ouvrage"),
    "site_no": (
        "Site No",
        "Site No.",
        "No Site",
        "No site",
        "No_SURVERSE",
        "No surverse",
        "No ouvrage",
    ),
    "site_name": (
        "Site Nom",
        "Nom site",
        "Nom du site",
        "IDENTIFICATION",
        "Nom ouvrage",
        "Nom Ouvrage",
    ),
    "date": ("Date", "Jour", "Date observation", "Date du débordement"),
    "month": ("Mois", "Month"),
    "precipitation_height": (
        "Précipitations Hauteur",
        "Précipitation Hauteur",
        "Precipitations Hauteur",
    ),
    "precipitation_type": (
        "Précipitations Type",
        "Précipitation Type",
        "Precipitations Type",
    ),
    "duration": (
        "Surverses Durée",
        "Surverse Durée",
        "Surverses Duree",
        "Surverse Duree",
        "Durée",
        "Duree",
        "DB",
    ),
    "context": (
        "Surverses Code contexte",
        "Surverse Code contexte",
        "Code contexte",
        "Contexte",
        "R",
    ),
    "non_followed": ("Non suivi", "Non-suivi", "Non suivie"),
    "discharge_data": ("Donnée Rejet", "Donnee Rejet", "Données Rejet"),
}

FRENCH_MONTHS: dict[str, int] = {
    "janvier": 1,
    "janv": 1,
    "fevrier": 2,
    "fevr": 2,
    "mars": 3,
    "avril": 4,
    "avr": 4,
    "mai": 5,
    "juin": 6,
    "juillet": 7,
    "juil": 7,
    "aout": 8,
    "septembre": 9,
    "sept": 9,
    "octobre": 10,
    "oct": 10,
    "novembre": 11,
    "nov": 11,
    "decembre": 12,
    "dec": 12,
}
ENGLISH_MONTHS: dict[str, int] = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}
MONTH_TOKENS = {**FRENCH_MONTHS, **ENGLISH_MONTHS}

CONTEXT_COLUMNS = (
    "overflow_rain_duration_minutes",
    "overflow_snowmelt_duration_minutes",
    "overflow_planned_work_duration_minutes",
    "overflow_dry_weather_duration_minutes",
    "overflow_emergency_duration_minutes",
    "overflow_north_discharge_duration_minutes",
    "overflow_south_discharge_duration_minutes",
    "overflow_other_context_duration_minutes",
)

MEASUREMENT_COLUMNS = (
    "overflow_total_duration_minutes",
    "overflow_event_day_count",
    "overflow_positive_site_count",
    "overflow_positive_site_day_count",
    "overflow_observed_site_count",
    "overflow_max_site_day_duration_minutes",
    "overflow_mean_positive_site_day_duration_minutes",
    "overflow_non_followed_site_day_count",
    "overflow_invalid_omaeu_site_day_count",
    *CONTEXT_COLUMNS,
)


@dataclass(frozen=True)
class ParseResult:
    frame: pd.DataFrame
    rejected: list[dict[str, Any]]
    available_periods: set[pd.Period]
    metadata: dict[str, Any]


def text(value: Any) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def ascii_fold(value: Any) -> str:
    normalized = unicodedata.normalize("NFKD", text(value))
    return "".join(
        character for character in normalized if not unicodedata.combining(character)
    )


def key(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", ascii_fold(value).casefold())


def normalized_name(value: Any) -> str:
    folded = ascii_fold(value).casefold()
    folded = re.sub(r"\b(trop[\s-]*plein|tp|sp|station de pompage)\b", " ", folded)
    return re.sub(r"[^a-z0-9]+", " ", folded).strip()


def canonical_site_no(value: Any) -> str:
    raw = text(value).upper()
    raw = raw.replace("–", "-").replace("—", "-").replace("_", "-").replace("/", "-")
    raw = re.sub(r"\s+", "", raw)
    match = re.fullmatch(r"0*(\d{3,4})-0*(\d{1,2})([A-Z]+)", raw)
    if match:
        return f"{int(match.group(1)):04d}-{int(match.group(2)):02d}{match.group(3)}"
    compact_match = re.fullmatch(r"0*(\d{3,4})0*(\d{2})([A-Z]+)", raw)
    if compact_match:
        return (
            f"{int(compact_match.group(1)):04d}-"
            f"{int(compact_match.group(2)):02d}{compact_match.group(3)}"
        )
    return raw


def canonical_identifier(value: Any) -> str:
    value_text = text(value)
    if not value_text:
        return ""
    numeric = re.fullmatch(r"0*(\d+)(?:\.0+)?", value_text)
    return str(int(numeric.group(1))) if numeric else value_text.upper()


def parse_bool(value: Any) -> float:
    value_key = key(value)
    if not value_key:
        return np.nan
    if value_key in {"1", "true", "vrai", "yes", "oui", "x"}:
        return 1.0
    if value_key in {"0", "false", "faux", "no", "non"}:
        return 0.0
    return np.nan


def parse_number(value: Any) -> float:
    raw = text(value)
    if not raw:
        return np.nan
    compact = raw.replace(" ", "").replace("\u202f", "")
    if "," in compact and "." not in compact:
        compact = compact.replace(",", ".")
    compact = compact.replace("−", "-")
    try:
        return float(compact)
    except ValueError:
        return np.nan


def parse_duration(value: Any) -> tuple[float, bool, str]:
    raw = text(value)
    raw_key = key(raw)
    if not raw:
        return np.nan, False, "blank"
    if raw_key in {
        "ns",
        "nonsuivi",
        "nonsuivie",
        "nd",
        "nodata",
        "pasdedonnee",
        "pasdenregistreur",
    }:
        return np.nan, True, "non_followed"
    if raw_key in {"-", "--", "na", "nan", "null"}:
        return np.nan, False, "missing_marker"
    number = parse_number(raw)
    if math.isnan(number):
        return np.nan, False, "invalid"
    if number < 0:
        return number, False, "negative"
    return number, False, "numeric"


def parse_date_value(value: Any) -> pd.Timestamp | pd.NaT:
    raw = text(value)
    if not raw:
        return pd.NaT
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M:%S",
        "%d/%m/%Y %H:%M:%S",
    )
    for date_format in formats:
        parsed = pd.to_datetime(raw, format=date_format, errors="coerce")
        if not pd.isna(parsed):
            return pd.Timestamp(parsed)
    numeric = parse_number(raw)
    if not math.isnan(numeric) and 30000 <= numeric <= 60000:
        parsed = pd.to_datetime(
            numeric, unit="D", origin="1899-12-30", errors="coerce"
        )
        return pd.Timestamp(parsed) if not pd.isna(parsed) else pd.NaT
    try:
        parsed = pd.to_datetime(raw, errors="coerce", dayfirst=True, format="mixed")
    except (TypeError, ValueError):
        parsed = pd.to_datetime(raw, errors="coerce", dayfirst=True)
    return pd.Timestamp(parsed) if not pd.isna(parsed) else pd.NaT


def detect_encoding_and_delimiter(path: Path) -> tuple[str, str]:
    encodings = ("utf-8-sig", "utf-8", "cp1252", "latin1")
    for encoding in encodings:
        try:
            sample = path.read_text(encoding=encoding, errors="strict")[:100000]
        except UnicodeDecodeError:
            continue
        try:
            delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
        except csv.Error:
            delimiter = ","
        return encoding, delimiter
    return "latin1", ","


def read_ragged_csv(path: Path) -> tuple[list[list[str]], str, str]:
    encoding, delimiter = detect_encoding_and_delimiter(path)
    rows: list[list[str]] = []
    with path.open("r", encoding=encoding, newline="", errors="replace") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        for row in reader:
            rows.append([text(cell) for cell in row])
    return rows, encoding, delimiter


def resolve_columns(columns: Sequence[str]) -> dict[str, str]:
    by_key: dict[str, list[str]] = defaultdict(list)
    for column in columns:
        by_key[key(column)].append(column)
    resolved: dict[str, str] = {}
    for semantic, aliases in MODERN_ALIASES.items():
        for alias in aliases:
            matches = by_key.get(key(alias), [])
            if matches:
                resolved[semantic] = matches[0]
                break
    return resolved


def find_header_row(rows: Sequence[Sequence[str]], search_limit: int = 100) -> int | None:
    best_index: int | None = None
    best_score = -1
    for index, row in enumerate(rows[:search_limit]):
        row_keys = {key(cell) for cell in row if text(cell)}
        score = 0
        for aliases in MODERN_ALIASES.values():
            if any(key(alias) in row_keys for alias in aliases):
                score += 1
        required_hits = sum(
            1
            for semantic in ("date", "site_no", "duration")
            if any(key(alias) in row_keys for alias in MODERN_ALIASES[semantic])
        )
        if required_hits == 3 and score > best_score:
            best_index = index
            best_score = score
    return best_index


def frame_from_ragged_rows(
    rows: Sequence[Sequence[str]],
    header_index: int,
) -> pd.DataFrame:
    header = [text(cell) or f"unnamed_{index}" for index, cell in enumerate(rows[header_index])]
    width = len(header)
    records: list[list[str]] = []
    for row in rows[header_index + 1 :]:
        if len(row) < width:
            padded = list(row) + [""] * (width - len(row))
        else:
            padded = list(row[:width])
        records.append(padded)
    frame = pd.DataFrame(records, columns=header, dtype=object)
    return frame


def classify_context(value: Any) -> str:
    raw = ascii_fold(value).upper()
    tokens = {token for token in re.split(r"[^A-Z0-9]+", raw) if token}
    if "TPL" in tokens or ("TRAVAUX" in tokens and "PLANIFIES" in tokens):
        return "planned_work"
    if "TS" in tokens or ("TEMPS" in tokens and "SEC" in tokens):
        return "dry_weather"
    if "U" in tokens or "URGENCE" in tokens:
        return "emergency"
    if "F" in tokens or "FONTE" in tokens:
        return "snowmelt"
    if "P" in tokens or "PLUIE" in tokens:
        return "rain"
    if "N" in tokens:
        return "north_discharge"
    if "S" in tokens:
        return "south_discharge"
    return "other"


def modern_repeated_header(row: Mapping[str, Any], resolved: Mapping[str, str]) -> bool:
    date_value = key(row.get(resolved.get("date", ""), ""))
    site_value = key(row.get(resolved.get("site_no", ""), ""))
    duration_value = key(row.get(resolved.get("duration", ""), ""))
    return (
        date_value in {"date", "jour"}
        or site_value in {"siteno", "nosite", "nosurverse"}
        or duration_value in {"surversesduree", "surverseduree", "duree", "db"}
    )


def normalize_modern_file(path: Path, expected_years: tuple[int, ...]) -> ParseResult:
    rows, encoding, delimiter = read_ragged_csv(path)
    header_index = find_header_row(rows)
    if header_index is None:
        raise RuntimeError(
            f"Could not locate a modern long-format header in {path.name}."
        )
    frame = frame_from_ragged_rows(rows, header_index)
    resolved = resolve_columns(list(frame.columns))
    missing = [
        semantic
        for semantic in ("date", "site_no", "duration")
        if semantic not in resolved
    ]
    if missing:
        raise RuntimeError(
            f"{path.name} is missing required semantic columns: {missing}. "
            f"Columns: {list(frame.columns)}"
        )

    normalized_records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    available_periods: set[pd.Period] = set()

    for offset, row in frame.iterrows():
        source_row = int(header_index + 2 + offset)
        row_dict = row.to_dict()
        if modern_repeated_header(row_dict, resolved):
            rejected.append(
                {
                    "source_file": path.name,
                    "source_row": source_row,
                    "reason": "repeated_header",
                    "raw_json": json.dumps(row_dict, ensure_ascii=False, default=str),
                }
            )
            continue

        key_values = [
            text(row_dict.get(resolved.get(semantic, ""), ""))
            for semantic in ("date", "site_no", "duration", "site_name")
        ]
        if not any(key_values):
            rejected.append(
                {
                    "source_file": path.name,
                    "source_row": source_row,
                    "reason": "empty_or_footer_row",
                    "raw_json": json.dumps(row_dict, ensure_ascii=False, default=str),
                }
            )
            continue

        date_value = parse_date_value(row_dict.get(resolved["date"], ""))
        duration, duration_non_followed, duration_status = parse_duration(
            row_dict.get(resolved["duration"], "")
        )
        site_no = canonical_site_no(row_dict.get(resolved["site_no"], ""))
        site_name = text(row_dict.get(resolved.get("site_name", ""), ""))
        site_id = canonical_identifier(row_dict.get(resolved.get("site_id", ""), ""))
        site_omaeu = canonical_identifier(
            row_dict.get(resolved.get("site_omaeu", ""), "")
        )

        if pd.isna(date_value):
            benign = not site_no and not site_name and duration_status in {
                "blank",
                "missing_marker",
                "invalid",
            }
            rejected.append(
                {
                    "source_file": path.name,
                    "source_row": source_row,
                    "reason": (
                        "invalid_non_observation_row"
                        if benign
                        else "invalid_date_observation"
                    ),
                    "raw_json": json.dumps(row_dict, ensure_ascii=False, default=str),
                }
            )
            continue

        if date_value.year not in expected_years:
            rejected.append(
                {
                    "source_file": path.name,
                    "source_row": source_row,
                    "reason": "date_outside_expected_year",
                    "raw_json": json.dumps(row_dict, ensure_ascii=False, default=str),
                }
            )
            continue

        if duration_status in {"invalid", "negative"}:
            rejected.append(
                {
                    "source_file": path.name,
                    "source_row": source_row,
                    "reason": f"{duration_status}_duration_observation",
                    "raw_json": json.dumps(row_dict, ensure_ascii=False, default=str),
                }
            )
            continue

        if not site_no and not site_name:
            rejected.append(
                {
                    "source_file": path.name,
                    "source_row": source_row,
                    "reason": "missing_site_identity",
                    "raw_json": json.dumps(row_dict, ensure_ascii=False, default=str),
                }
            )
            continue

        period = date_value.to_period("M")
        available_periods.add(period)
        context_raw = text(row_dict.get(resolved.get("context", ""), ""))
        explicit_non_followed = parse_bool(
            row_dict.get(resolved.get("non_followed", ""), "")
        )
        non_followed = (
            1
            if duration_non_followed or explicit_non_followed == 1.0
            else 0
        )
        omaeu_valid = parse_bool(
            row_dict.get(resolved.get("omaeu_valid", ""), "")
        )

        normalized_records.append(
            {
                "source_file": path.name,
                "source_format": "modern_long_csv",
                "source_row": source_row,
                "date": date_value.normalize(),
                "period_month": str(period),
                "site_no": site_no,
                "site_name": site_name,
                "site_id": site_id,
                "site_omaeu": site_omaeu,
                "site_sector": text(
                    row_dict.get(resolved.get("site_sector", ""), "")
                ),
                "duration_minutes": duration,
                "context_raw": context_raw,
                "context_category": classify_context(context_raw),
                "non_followed": non_followed,
                "omaeu_valid": omaeu_valid,
                "precipitation_height": parse_number(
                    row_dict.get(resolved.get("precipitation_height", ""), "")
                ),
                "precipitation_type": text(
                    row_dict.get(resolved.get("precipitation_type", ""), "")
                ),
                "discharge_data": parse_bool(
                    row_dict.get(resolved.get("discharge_data", ""), "")
                ),
            }
        )

    normalized = pd.DataFrame.from_records(normalized_records)
    metadata = {
        "source_file": path.name,
        "strategy": "modern_long_csv",
        "encoding": encoding,
        "delimiter": repr(delimiter),
        "header_row": header_index + 1,
        "raw_row_count": len(rows),
        "normalized_row_count": len(normalized),
        "rejected_row_count": len(rejected),
        "available_month_count": len(available_periods),
        "min_month": str(min(available_periods)) if available_periods else "",
        "max_month": str(max(available_periods)) if available_periods else "",
        "resolved_columns": resolved,
    }
    return ParseResult(normalized, rejected, available_periods, metadata)


def period_from_cells(cells: Sequence[str], expected_years: tuple[int, ...]) -> pd.Period | None:
    joined = " ".join(text(cell) for cell in cells if text(cell))
    folded = ascii_fold(joined).casefold()
    year_match = re.search(r"\b(20(?:1[3-9]|2[0-5]))\b", folded)
    year = int(year_match.group(1)) if year_match else None
    month = None
    for token, number in MONTH_TOKENS.items():
        if re.search(rf"\b{re.escape(token)}\b", folded):
            month = number
            break
    if year is None and len(expected_years) == 1:
        year = expected_years[0]
    if year is None or month is None or year not in expected_years:
        return None
    return pd.Period(year=year, month=month, freq="M")


def legacy_fixed_positions(row: Sequence[str]) -> list[dict[str, int]]:
    row_keys = [key(cell) for cell in row]
    blocks: list[dict[str, int]] = []
    for start, cell_key in enumerate(row_keys):
        if cell_key not in {"cle", "key"}:
            continue
        window_end = min(len(row_keys), start + 12)
        positions: dict[str, int] = {"key": start}
        for index in range(start + 1, window_end):
            current = row_keys[index]
            if current in {"nosurverse", "nosurv", "nosite"} and "site_no" not in positions:
                positions["site_no"] = index
            elif current in {"suiv", "suivi"} and "site_sector" not in positions:
                positions["site_sector"] = index
            elif current in {"identification", "nom", "nomouvrage"} and "site_name" not in positions:
                positions["site_name"] = index
        if {"site_no", "site_sector", "site_name"}.issubset(positions):
            blocks.append(positions)
    return blocks


def legacy_day_metric_map(
    rows: Sequence[Sequence[str]],
    header_index: int,
    block: Mapping[str, int],
    block_end: int,
) -> list[tuple[int, int, str]]:
    # Legacy sheets generally use one row for day numbers and one row for
    # DB/R metric labels. Stop before the first data row so numeric durations
    # are never misread as day numbers.
    candidate_indices = [
        index
        for index in range(max(0, header_index - 2), min(len(rows), header_index + 2))
    ]
    day_markers: dict[int, int] = {}
    metric_markers: dict[int, str] = {}

    for candidate_index in candidate_indices:
        row = rows[candidate_index]
        for column in range(block["site_name"] + 1, min(block_end, len(row))):
            value = text(row[column])
            value_key = key(value)
            day_match = re.fullmatch(r"(?:jour|j)?0?([1-9]|[12]\d|3[01])", value_key)
            if day_match:
                day_markers[column] = int(day_match.group(1))
            if value_key in {"db", "duree", "duration"}:
                metric_markers[column] = "DB"
            elif value_key in {"r", "raison", "contexte"}:
                metric_markers[column] = "R"

    if day_markers:
        sorted_days = sorted(day_markers.items())
        for position, (column, day) in enumerate(sorted_days):
            next_column = (
                sorted_days[position + 1][0]
                if position + 1 < len(sorted_days)
                else block_end
            )
            for fill_column in range(column, next_column):
                day_markers.setdefault(fill_column, day)

    mapping: list[tuple[int, int, str]] = []
    for column in range(block["site_name"] + 1, block_end):
        day = day_markers.get(column)
        metric = metric_markers.get(column)
        if day is not None and metric is not None:
            mapping.append((column, day, metric))

    if mapping:
        return mapping

    # Common legacy structure: fixed identity columns followed by DB/R pairs.
    start = block["site_name"] + 1
    available_columns = max(0, block_end - start)
    pair_count = min(31, available_columns // 2)
    return [
        (start + 2 * (day - 1), day, "DB")
        if metric == "DB"
        else (start + 2 * (day - 1) + 1, day, "R")
        for day in range(1, pair_count + 1)
        for metric in ("DB", "R")
    ]


def normalize_legacy_file(path: Path, expected_years: tuple[int, ...]) -> ParseResult:
    rows, encoding, delimiter = read_ragged_csv(path)
    normalized_records: list[dict[str, Any]] = []
    rejected: list[dict[str, Any]] = []
    available_periods: set[pd.Period] = set()

    current_period: pd.Period | None = None
    active_header_index: int | None = None
    active_blocks: list[dict[str, Any]] = []
    detected_periods: list[pd.Period] = []

    for row_index, row in enumerate(rows):
        detected = period_from_cells(row, expected_years)
        if detected is not None:
            current_period = detected
            detected_periods.append(detected)
            available_periods.add(detected)

        fixed_blocks = legacy_fixed_positions(row)
        if fixed_blocks:
            active_header_index = row_index
            active_blocks = []
            for block_position, fixed in enumerate(fixed_blocks):
                block_end = (
                    fixed_blocks[block_position + 1]["key"]
                    if block_position + 1 < len(fixed_blocks)
                    else len(row)
                )
                active_blocks.append(
                    {
                        "fixed": fixed,
                        "block_end": block_end,
                        "day_metrics": legacy_day_metric_map(
                            rows, row_index, fixed, block_end
                        ),
                    }
                )
            continue

        if active_header_index is None or not active_blocks:
            continue
        if row_index <= active_header_index:
            continue
        if legacy_fixed_positions(row):
            continue

        # Ignore short legend/title rows while preserving ragged data rows.
        if not any(text(cell) for cell in row):
            continue

        for block_number, block_spec in enumerate(active_blocks, start=1):
            fixed = block_spec["fixed"]
            maximum_fixed_index = max(fixed.values())
            if maximum_fixed_index >= len(row):
                continue

            raw_key = text(row[fixed["key"]])
            raw_site_no = text(row[fixed["site_no"]])
            raw_sector = text(row[fixed["site_sector"]])
            raw_name = text(row[fixed["site_name"]])

            if not any((raw_key, raw_site_no, raw_name)):
                continue
            if key(raw_key) in {"cle", "key"} or key(raw_site_no) in {
                "nosurverse",
                "nosite",
            }:
                continue

            if current_period is None:
                rejected.append(
                    {
                        "source_file": path.name,
                        "source_row": row_index + 1,
                        "reason": "legacy_observation_without_month_context",
                        "raw_json": json.dumps(row, ensure_ascii=False),
                    }
                )
                continue

            site_no = canonical_site_no(raw_site_no)
            site_name = raw_name
            site_id = canonical_identifier(raw_key)

            day_values: dict[int, dict[str, str]] = defaultdict(dict)
            for column, day, metric in block_spec["day_metrics"]:
                if column < len(row):
                    day_values[day][metric] = text(row[column])

            emitted = 0
            for day, values in sorted(day_values.items()):
                duration_raw = values.get("DB", "")
                context_raw = values.get("R", "")
                if not duration_raw and not context_raw:
                    continue
                try:
                    date_value = pd.Timestamp(
                        year=current_period.year,
                        month=current_period.month,
                        day=day,
                    )
                except ValueError:
                    continue

                duration, duration_non_followed, duration_status = parse_duration(
                    duration_raw
                )
                if duration_status in {"invalid", "negative"}:
                    rejected.append(
                        {
                            "source_file": path.name,
                            "source_row": row_index + 1,
                            "reason": f"legacy_{duration_status}_duration",
                            "raw_json": json.dumps(
                                {
                                    "block": block_number,
                                    "day": day,
                                    "site_no": raw_site_no,
                                    "site_name": raw_name,
                                    "duration": duration_raw,
                                    "context": context_raw,
                                },
                                ensure_ascii=False,
                            ),
                        }
                    )
                    continue

                normalized_records.append(
                    {
                        "source_file": path.name,
                        "source_format": "legacy_month_matrix_csv",
                        "source_row": row_index + 1,
                        "date": date_value,
                        "period_month": str(current_period),
                        "site_no": site_no,
                        "site_name": site_name,
                        "site_id": site_id,
                        "site_omaeu": "",
                        "site_sector": raw_sector,
                        "duration_minutes": duration,
                        "context_raw": context_raw,
                        "context_category": classify_context(context_raw),
                        "non_followed": 1 if duration_non_followed else 0,
                        "omaeu_valid": np.nan,
                        "precipitation_height": np.nan,
                        "precipitation_type": "",
                        "discharge_data": np.nan,
                    }
                )
                emitted += 1

            if emitted == 0:
                # A data row with identity but no DB/R values is not an error;
                # it is usually a no-overflow line or a legend.
                continue

    normalized = pd.DataFrame.from_records(normalized_records)

    # If month labels were present but no data values were emitted for a month,
    # retain that month as available. This allows zero-overflow months to remain
    # observed rather than being treated as missing.
    available_periods.update(detected_periods)

    metadata = {
        "source_file": path.name,
        "strategy": "legacy_month_matrix_csv",
        "encoding": encoding,
        "delimiter": repr(delimiter),
        "raw_row_count": len(rows),
        "normalized_row_count": len(normalized),
        "rejected_row_count": len(rejected),
        "detected_header_count": sum(bool(legacy_fixed_positions(row)) for row in rows),
        "available_month_count": len(available_periods),
        "min_month": str(min(available_periods)) if available_periods else "",
        "max_month": str(max(available_periods)) if available_periods else "",
    }
    if normalized.empty:
        raise RuntimeError(
            f"Legacy parser produced no observations for {path.name}. "
            "Inspect the CSV conversion layout before model ingestion."
        )
    return ParseResult(normalized, rejected, available_periods, metadata)


def read_zone_universe(path: Path, zone_id_column: str) -> list[str]:
    suffix = path.suffix.casefold()
    if suffix == ".parquet":
        frame = pd.read_parquet(path, columns=[zone_id_column])
    elif suffix == ".csv":
        frame = pd.read_csv(path, usecols=[zone_id_column], dtype=str)
    else:
        raise ValueError(f"Unsupported zone table format: {path}")
    zones = sorted({text(value) for value in frame[zone_id_column] if text(value)})
    if len(zones) != len(frame[zone_id_column].dropna().astype(str).drop_duplicates()):
        # Duplicate rows are acceptable in a panel table; only the unique zone
        # universe is used.
        pass
    if not zones:
        raise RuntimeError(f"No zone identifiers found in {path}.")
    return zones


def read_resolved_mapping(path: Path) -> pd.DataFrame:
    mapping = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"site_no", "site_name", "benchmark_zone_id"}
    missing = sorted(required - set(mapping.columns))
    if missing:
        raise RuntimeError(
            f"Resolved site mapping is missing columns {missing}: {path}"
        )
    for optional in ("site_id", "site_omaeu", "final_status"):
        if optional not in mapping.columns:
            mapping[optional] = ""
    mapping["site_no_canonical"] = mapping["site_no"].map(canonical_site_no)
    mapping["site_id_canonical"] = mapping["site_id"].map(canonical_identifier)
    mapping["site_omaeu_canonical"] = mapping["site_omaeu"].map(canonical_identifier)
    mapping["site_name_normalized"] = mapping["site_name"].map(normalized_name)
    mapping["benchmark_zone_id"] = mapping["benchmark_zone_id"].map(text)
    mapping["mapping_ready"] = mapping["benchmark_zone_id"].ne("")
    return mapping


def unique_lookup(
    frame: pd.DataFrame,
    key_columns: Sequence[str],
    value_column: str,
    ready_only: bool = True,
) -> dict[tuple[str, ...], str]:
    working = frame.loc[frame["mapping_ready"]].copy() if ready_only else frame.copy()
    result: dict[tuple[str, ...], str] = {}
    grouped = working.groupby(list(key_columns), dropna=False, sort=False)
    for group_key, group in grouped:
        key_tuple = group_key if isinstance(group_key, tuple) else (group_key,)
        if any(not text(value) for value in key_tuple):
            continue
        values = sorted({text(value) for value in group[value_column] if text(value)})
        if len(values) == 1:
            result[tuple(text(value) for value in key_tuple)] = values[0]
    return result


def map_historical_observations(
    daily: pd.DataFrame,
    mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    exact_site = unique_lookup(
        mapping, ["site_no_canonical"], "benchmark_zone_id"
    )
    exact_composite = unique_lookup(
        mapping,
        ["site_omaeu_canonical", "site_id_canonical"],
        "benchmark_zone_id",
    )
    exact_name = unique_lookup(
        mapping, ["site_name_normalized"], "benchmark_zone_id"
    )

    mapped = daily.copy()
    mapped["site_no_canonical"] = mapped["site_no"].map(canonical_site_no)
    mapped["site_id_canonical"] = mapped["site_id"].map(canonical_identifier)
    mapped["site_omaeu_canonical"] = mapped["site_omaeu"].map(canonical_identifier)
    mapped["site_name_normalized"] = mapped["site_name"].map(normalized_name)
    mapped["benchmark_zone_id"] = ""
    mapped["historical_mapping_method"] = "unresolved"

    for index, row in mapped.iterrows():
        site_no = text(row["site_no_canonical"])
        composite = (
            text(row["site_omaeu_canonical"]),
            text(row["site_id_canonical"]),
        )
        name = text(row["site_name_normalized"])

        if site_no and (site_no,) in exact_site:
            mapped.at[index, "benchmark_zone_id"] = exact_site[(site_no,)]
            mapped.at[index, "historical_mapping_method"] = "exact_site_no"
        elif all(composite) and composite in exact_composite:
            mapped.at[index, "benchmark_zone_id"] = exact_composite[composite]
            mapped.at[index, "historical_mapping_method"] = (
                "exact_omaeu_site_id"
            )
        elif name and (name,) in exact_name:
            mapped.at[index, "benchmark_zone_id"] = exact_name[(name,)]
            mapped.at[index, "historical_mapping_method"] = (
                "exact_unique_normalized_name"
            )

    mapped["spatially_resolved"] = mapped["benchmark_zone_id"].ne("").astype("int8")

    identity_columns = [
        "site_no_canonical",
        "site_name",
        "site_id_canonical",
        "site_omaeu_canonical",
        "historical_mapping_method",
        "benchmark_zone_id",
    ]
    resolution = (
        mapped.groupby(identity_columns, dropna=False, sort=True)
        .agg(
            min_date=("date", "min"),
            max_date=("date", "max"),
            observation_count=("date", "size"),
            positive_duration_observation_count=(
                "duration_minutes",
                lambda values: int(pd.Series(values).fillna(0).gt(0).sum()),
            ),
            total_overflow_duration_minutes=(
                "duration_minutes",
                lambda values: float(pd.Series(values).fillna(0).sum()),
            ),
        )
        .reset_index()
    )
    resolution["min_date"] = pd.to_datetime(resolution["min_date"]).dt.strftime(
        "%Y-%m-%d"
    )
    resolution["max_date"] = pd.to_datetime(resolution["max_date"]).dt.strftime(
        "%Y-%m-%d"
    )
    return mapped, resolution


def deduplicate_daily_observations(
    daily: pd.DataFrame,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    working = daily.copy()
    working["duration_minutes"] = pd.to_numeric(
        working["duration_minutes"], errors="coerce"
    )

    identity = working["site_no_canonical"].where(
        working["site_no_canonical"].ne(""),
        working["site_name_normalized"],
    )
    working["_daily_identity"] = identity
    key_columns = ["date", "_daily_identity", "source_file"]

    duplicate_mask = working.duplicated(key_columns, keep=False)
    duplicate_records: list[dict[str, Any]] = []
    if duplicate_mask.any():
        for keys, group in working.loc[duplicate_mask].groupby(
            key_columns, dropna=False, sort=True
        ):
            # Exact repeated rows are safely collapsed. Conflicting values are
            # retained and reported because they may represent multiple
            # structures sharing an incomplete legacy identity.
            comparable = group[
                [
                    "duration_minutes",
                    "context_raw",
                    "site_no_canonical",
                    "site_id_canonical",
                    "site_omaeu_canonical",
                ]
            ].fillna("")
            if len(comparable.drop_duplicates()) == 1:
                keep_index = group.index[0]
                drop_indices = group.index[1:]
                working = working.drop(index=drop_indices)
                duplicate_records.append(
                    {
                        "source_file": text(keys[2]),
                        "source_row": "|".join(
                            str(value) for value in group["source_row"].tolist()
                        ),
                        "reason": "exact_duplicate_site_day_collapsed",
                        "raw_json": json.dumps(
                            {
                                "date": str(keys[0]),
                                "identity": text(keys[1]),
                                "kept_index": int(keep_index),
                                "collapsed_count": len(group) - 1,
                            },
                            ensure_ascii=False,
                        ),
                    }
                )
            else:
                duplicate_records.append(
                    {
                        "source_file": text(keys[2]),
                        "source_row": "|".join(
                            str(value) for value in group["source_row"].tolist()
                        ),
                        "reason": "conflicting_duplicate_site_day_retained",
                        "raw_json": group.to_json(
                            orient="records", force_ascii=False, date_format="iso"
                        ),
                    }
                )

    return working.drop(columns=["_daily_identity"]), duplicate_records


def build_monthly_aggregation(
    daily: pd.DataFrame,
    all_available_periods: set[pd.Period],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    working = daily.copy()
    working["duration_minutes"] = pd.to_numeric(
        working["duration_minutes"], errors="coerce"
    )
    working["positive_duration"] = working["duration_minutes"].fillna(0).clip(lower=0)
    working["is_positive"] = working["positive_duration"].gt(0)
    working["period_month"] = pd.PeriodIndex(working["period_month"], freq="M").astype(str)

    month_coverage_rows: list[dict[str, Any]] = []
    for period in sorted(all_available_periods):
        period_string = str(period)
        group = working.loc[working["period_month"] == period_string]
        total_duration = float(group["positive_duration"].sum())
        mapped_duration = float(
            group.loc[group["spatially_resolved"].eq(1), "positive_duration"].sum()
        )
        unresolved_duration = total_duration - mapped_duration
        if total_duration > 0:
            duration_fraction = mapped_duration / total_duration
        else:
            duration_fraction = 1.0
        total_positive_rows = int(group["is_positive"].sum())
        mapped_positive_rows = int(
            (group["is_positive"] & group["spatially_resolved"].eq(1)).sum()
        )
        row_fraction = (
            mapped_positive_rows / total_positive_rows
            if total_positive_rows > 0
            else 1.0
        )
        month_coverage_rows.append(
            {
                "period_month": period_string,
                "overflow_month_total_duration_minutes": total_duration,
                "overflow_month_mapped_duration_minutes": mapped_duration,
                "overflow_month_unresolved_duration_minutes": unresolved_duration,
                "overflow_month_spatial_duration_coverage_fraction": duration_fraction,
                "overflow_month_positive_row_coverage_fraction": row_fraction,
            }
        )
    month_coverage = pd.DataFrame(month_coverage_rows)

    resolved = working.loc[working["spatially_resolved"].eq(1)].copy()
    if resolved.empty:
        columns = ["benchmark_zone_id", "period_month", *MEASUREMENT_COLUMNS]
        return pd.DataFrame(columns=columns), month_coverage

    context_column_map = {
        "rain": "overflow_rain_duration_minutes",
        "snowmelt": "overflow_snowmelt_duration_minutes",
        "planned_work": "overflow_planned_work_duration_minutes",
        "dry_weather": "overflow_dry_weather_duration_minutes",
        "emergency": "overflow_emergency_duration_minutes",
        "north_discharge": "overflow_north_discharge_duration_minutes",
        "south_discharge": "overflow_south_discharge_duration_minutes",
        "other": "overflow_other_context_duration_minutes",
    }
    for category, column in context_column_map.items():
        resolved[column] = np.where(
            resolved["context_category"].eq(category),
            resolved["positive_duration"],
            0.0,
        )

    positive = resolved.loc[resolved["is_positive"]].copy()
    grouped = resolved.groupby(
        ["benchmark_zone_id", "period_month"], dropna=False, sort=True
    )

    records: list[dict[str, Any]] = []
    for (zone_id, period_month), group in grouped:
        positive_group = group.loc[group["is_positive"]]
        duration_values = positive_group["positive_duration"]
        records.append(
            {
                "benchmark_zone_id": text(zone_id),
                "period_month": text(period_month),
                "overflow_total_duration_minutes": float(
                    group["positive_duration"].sum()
                ),
                "overflow_event_day_count": int(
                    positive_group["date"].dt.normalize().nunique()
                ),
                "overflow_positive_site_count": int(
                    positive_group["site_no_canonical"]
                    .where(
                        positive_group["site_no_canonical"].ne(""),
                        positive_group["site_name_normalized"],
                    )
                    .nunique()
                ),
                "overflow_positive_site_day_count": int(len(positive_group)),
                "overflow_observed_site_count": int(
                    group["site_no_canonical"]
                    .where(
                        group["site_no_canonical"].ne(""),
                        group["site_name_normalized"],
                    )
                    .nunique()
                ),
                "overflow_max_site_day_duration_minutes": (
                    float(duration_values.max()) if not duration_values.empty else 0.0
                ),
                "overflow_mean_positive_site_day_duration_minutes": (
                    float(duration_values.mean()) if not duration_values.empty else 0.0
                ),
                "overflow_non_followed_site_day_count": int(
                    group["non_followed"].fillna(0).astype(float).gt(0).sum()
                ),
                "overflow_invalid_omaeu_site_day_count": int(
                    group["omaeu_valid"].fillna(1).astype(float).eq(0).sum()
                ),
                **{
                    column: float(group[column].sum())
                    for column in CONTEXT_COLUMNS
                },
            }
        )
    return pd.DataFrame.from_records(records), month_coverage


def build_complete_memory_panel(
    zones: Sequence[str],
    start_month: pd.Period,
    end_month: pd.Period,
    available_periods: set[pd.Period],
    aggregate: pd.DataFrame,
    month_coverage: pd.DataFrame,
    zone_id_column: str,
) -> pd.DataFrame:
    periods = list(pd.period_range(start_month, end_month, freq="M"))
    panel = pd.MultiIndex.from_product(
        [list(zones), [str(period) for period in periods]],
        names=[zone_id_column, "period_month"],
    ).to_frame(index=False)

    aggregate_for_join = aggregate.rename(
        columns={"benchmark_zone_id": zone_id_column}
    )
    panel = panel.merge(
        aggregate_for_join,
        on=[zone_id_column, "period_month"],
        how="left",
        validate="one_to_one",
    )
    panel = panel.merge(
        month_coverage,
        on="period_month",
        how="left",
        validate="many_to_one",
    )

    available_strings = {str(period) for period in available_periods}
    panel["overflow_data_available"] = (
        panel["period_month"].isin(available_strings).astype("int8")
    )

    for column in MEASUREMENT_COLUMNS:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
        available_mask = panel["overflow_data_available"].eq(1)
        panel.loc[available_mask, column] = panel.loc[
            available_mask, column
        ].fillna(0.0)
        panel.loc[~available_mask, column] = np.nan

    coverage_columns = [
        "overflow_month_total_duration_minutes",
        "overflow_month_mapped_duration_minutes",
        "overflow_month_unresolved_duration_minutes",
        "overflow_month_spatial_duration_coverage_fraction",
        "overflow_month_positive_row_coverage_fraction",
    ]
    for column in coverage_columns:
        panel[column] = pd.to_numeric(panel[column], errors="coerce")
        panel.loc[panel["overflow_data_available"].eq(0), column] = np.nan

    panel["period_month"] = panel["period_month"].astype(str)
    panel = panel.sort_values([zone_id_column, "period_month"]).reset_index(drop=True)
    return panel


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_parquet(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(path, index=False)
    except ImportError as exc:
        raise RuntimeError(
            "Writing Parquet requires pyarrow or fastparquet in the active environment."
        ) from exc


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build historical tract-month wastewater-overflow memory."
    )
    parser.add_argument(
        "--annual-dir",
        type=Path,
        default=Path("data/external/montreal_wastewater_overflows/raw/annual"),
    )
    parser.add_argument(
        "--resolved-site-mapping",
        type=Path,
        default=Path(
            "data/external/montreal_wastewater_overflows/outputs/"
            "site_location_resolution/overflow_site_mapping_resolved.csv"
        ),
    )
    parser.add_argument(
        "--zone-table",
        type=Path,
        default=Path(
            "urban_graph_benchmark/outputs/mtl_311_water_v0/"
            "datasets/tract_static_features.parquet"
        ),
    )
    parser.add_argument("--zone-id-column", default="zone_id")
    parser.add_argument("--start-month", default="2013-01")
    parser.add_argument("--end-month", default="2025-12")
    parser.add_argument("--expected-zone-count", type=int, default=540)
    parser.add_argument(
        "--minimum-overall-spatial-duration-coverage",
        type=float,
        default=0.0,
        help=(
            "Optional blocking threshold. A value of 0 keeps unresolved history "
            "explicit through coverage masks without blocking the build."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(
            "data/external/montreal_wastewater_overflows/outputs/historical_memory"
        ),
    )
    args = parser.parse_args()

    if not 0 <= args.minimum_overall_spatial_duration_coverage <= 1:
        parser.error(
            "--minimum-overall-spatial-duration-coverage must be between 0 and 1."
        )

    print(f"Building historical wastewater memory v{SCRIPT_VERSION}")

    required_paths = [args.annual_dir, args.resolved_site_mapping, args.zone_table]
    missing = [str(path) for path in required_paths if not path.exists()]
    for filename, _, _ in ANNUAL_FILES:
        path = args.annual_dir / filename
        if not path.exists():
            missing.append(str(path))
    if missing:
        raise FileNotFoundError(f"Missing required inputs: {missing}")

    start_period = pd.Period(args.start_month, freq="M")
    end_period = pd.Period(args.end_month, freq="M")
    if start_period > end_period:
        parser.error("--start-month must not be after --end-month.")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_frames: list[pd.DataFrame] = []
    all_rejected: list[dict[str, Any]] = []
    all_available_periods: set[pd.Period] = set()
    file_metadata: list[dict[str, Any]] = []
    parse_failures: list[dict[str, Any]] = []

    for filename, expected_years, format_kind in ANNUAL_FILES:
        path = args.annual_dir / filename
        print(f"  Parsing {filename} ({format_kind})")
        try:
            result = (
                normalize_legacy_file(path, expected_years)
                if format_kind == "legacy"
                else normalize_modern_file(path, expected_years)
            )
            all_frames.append(result.frame)
            all_rejected.extend(result.rejected)
            all_available_periods.update(result.available_periods)
            metadata = dict(result.metadata)
            metadata.update(
                {
                    "expected_years": list(expected_years),
                    "size_bytes": path.stat().st_size,
                    "sha256": sha256_file(path),
                    "status": "pass",
                }
            )
            file_metadata.append(metadata)
        except Exception as exc:  # noqa: BLE001
            failure = {
                "source_file": filename,
                "expected_years": list(expected_years),
                "format_kind": format_kind,
                "error": f"{type(exc).__name__}: {exc}",
            }
            parse_failures.append(failure)
            file_metadata.append({**failure, "status": "error"})
            print(f"    ERROR: {failure['error']}")

    if not all_frames:
        raise RuntimeError("No annual file produced normalized observations.")

    daily = pd.concat(all_frames, ignore_index=True, sort=False)
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    daily = daily.loc[
        daily["date"].notna()
        & daily["date"].dt.to_period("M").between(start_period, end_period)
    ].copy()
    daily["period_month"] = daily["date"].dt.to_period("M").astype(str)

    mapping = read_resolved_mapping(args.resolved_site_mapping)
    mapped_daily, site_resolution = map_historical_observations(daily, mapping)
    mapped_daily, duplicate_records = deduplicate_daily_observations(mapped_daily)
    all_rejected.extend(duplicate_records)

    mapped_daily = mapped_daily.sort_values(
        ["date", "site_no_canonical", "site_name_normalized", "source_file"]
    ).reset_index(drop=True)

    aggregate, month_coverage = build_monthly_aggregation(
        mapped_daily, all_available_periods
    )
    zones = read_zone_universe(args.zone_table, args.zone_id_column)
    if args.expected_zone_count is not None and len(zones) != args.expected_zone_count:
        raise RuntimeError(
            f"Expected {args.expected_zone_count} unique zones, found {len(zones)} "
            f"in {args.zone_table}."
        )

    memory_panel = build_complete_memory_panel(
        zones,
        start_period,
        end_period,
        all_available_periods,
        aggregate,
        month_coverage,
        args.zone_id_column,
    )

    expected_month_count = len(pd.period_range(start_period, end_period, freq="M"))
    expected_row_count = len(zones) * expected_month_count
    duplicate_panel_keys = int(
        memory_panel.duplicated([args.zone_id_column, "period_month"]).sum()
    )

    total_duration = float(
        mapped_daily["duration_minutes"].fillna(0).clip(lower=0).sum()
    )
    mapped_duration = float(
        mapped_daily.loc[
            mapped_daily["spatially_resolved"].eq(1), "duration_minutes"
        ]
        .fillna(0)
        .clip(lower=0)
        .sum()
    )
    overall_spatial_fraction = (
        mapped_duration / total_duration if total_duration > 0 else 1.0
    )

    unresolved = site_resolution.loc[
        site_resolution["benchmark_zone_id"].map(text).eq("")
    ].copy()
    unresolved = unresolved.sort_values(
        ["total_overflow_duration_minutes", "site_no_canonical"],
        ascending=[False, True],
    )

    daily_path = (
        args.output_dir / "wastewater_overflow_daily_2013_2025.parquet"
    )
    resolution_path = (
        args.output_dir / "historical_site_to_tract_resolution.csv"
    )
    unresolved_path = args.output_dir / "unresolved_historical_sites.csv"
    rejected_path = args.output_dir / "rejected_historical_rows.csv"
    memory_parquet_path = (
        args.output_dir / "tract_month_wastewater_memory_2013_2025.parquet"
    )
    memory_csv_path = (
        args.output_dir / "tract_month_wastewater_memory_2013_2025.csv"
    )

    write_parquet(mapped_daily, daily_path)
    site_resolution.to_csv(resolution_path, index=False)
    unresolved.to_csv(unresolved_path, index=False)
    pd.DataFrame(all_rejected).to_csv(rejected_path, index=False)
    write_parquet(memory_panel, memory_parquet_path)
    memory_panel.to_csv(memory_csv_path, index=False)

    available_in_scope = sorted(
        period
        for period in all_available_periods
        if start_period <= period <= end_period
    )
    unavailable_in_scope = [
        str(period)
        for period in pd.period_range(start_period, end_period, freq="M")
        if period not in all_available_periods
    ]

    mechanical_ready = (
        not parse_failures
        and len(memory_panel) == expected_row_count
        and duplicate_panel_keys == 0
        and mapped_daily["date"].notna().all()
        and mapped_daily["duration_minutes"].dropna().ge(0).all()
    )
    coverage_ready = (
        overall_spatial_fraction
        + 1e-12
        >= args.minimum_overall_spatial_duration_coverage
    )
    ready = mechanical_ready and coverage_ready

    audit = {
        "script_version": SCRIPT_VERSION,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "official_dataset_url": OFFICIAL_DATASET_URL,
        "input_policy": {
            "csv_only": True,
            "excluded_provenance_files": [
                "surverses20132015.xls",
                "datasurverses2016.xls",
            ],
            "conversion_pairs": {
                "surverses20132015.xls": "debordements20132015.csv",
                "datasurverses2016.xls": "debordements2016.csv",
            },
        },
        "period": {
            "start_month": str(start_period),
            "end_month": str(end_period),
            "expected_month_count": expected_month_count,
            "available_month_count": len(available_in_scope),
            "available_months": [str(period) for period in available_in_scope],
            "unavailable_months": unavailable_in_scope,
        },
        "zones": {
            "zone_table": str(args.zone_table),
            "zone_id_column": args.zone_id_column,
            "zone_count": len(zones),
            "expected_zone_count": args.expected_zone_count,
        },
        "files": file_metadata,
        "parse_failures": parse_failures,
        "daily": {
            "row_count": len(mapped_daily),
            "min_date": (
                mapped_daily["date"].min().strftime("%Y-%m-%d")
                if not mapped_daily.empty
                else ""
            ),
            "max_date": (
                mapped_daily["date"].max().strftime("%Y-%m-%d")
                if not mapped_daily.empty
                else ""
            ),
            "rejected_row_count": len(all_rejected),
            "resolved_row_count": int(mapped_daily["spatially_resolved"].sum()),
            "unresolved_row_count": int(
                mapped_daily["spatially_resolved"].eq(0).sum()
            ),
        },
        "spatial_resolution": {
            "historical_identity_count": len(site_resolution),
            "unresolved_identity_count": len(unresolved),
            "total_positive_duration_minutes": total_duration,
            "mapped_positive_duration_minutes": mapped_duration,
            "unresolved_positive_duration_minutes": total_duration - mapped_duration,
            "overall_spatial_duration_coverage_fraction": overall_spatial_fraction,
            "minimum_required_fraction": (
                args.minimum_overall_spatial_duration_coverage
            ),
        },
        "memory_panel": {
            "row_count": len(memory_panel),
            "expected_row_count": expected_row_count,
            "column_count": len(memory_panel.columns),
            "duplicate_zone_month_key_count": duplicate_panel_keys,
            "measurement_columns": list(MEASUREMENT_COLUMNS),
            "availability_column": "overflow_data_available",
            "sequence_cutoff_requirement": (
                "For a node at month t, load only memory months strictly before t."
            ),
        },
        "outputs": {
            "daily_parquet": str(daily_path),
            "site_resolution_csv": str(resolution_path),
            "unresolved_sites_csv": str(unresolved_path),
            "rejected_rows_csv": str(rejected_path),
            "memory_parquet": str(memory_parquet_path),
            "memory_csv": str(memory_csv_path),
        },
        "readiness": {
            "mechanical_ready": mechanical_ready,
            "coverage_ready": coverage_ready,
            "ready_for_historical_sequence_inputs": ready,
        },
    }

    audit_path = (
        args.output_dir / "historical_wastewater_memory_build_audit.json"
    )
    audit_path.write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True, default=str),
        encoding="utf-8",
    )

    report_lines = [
        "# Historical wastewater-overflow memory build",
        "",
        f"- Script version: `{SCRIPT_VERSION}`",
        f"- Daily normalized rows: **{len(mapped_daily):,}**",
        f"- Available months: **{len(available_in_scope)}/{expected_month_count}**",
        f"- Historical identities: **{len(site_resolution):,}**",
        f"- Unresolved identities: **{len(unresolved):,}**",
        (
            "- Spatial duration coverage: "
            f"**{overall_spatial_fraction:.6%}**"
        ),
        f"- Memory rows: **{len(memory_panel):,}/{expected_row_count:,}**",
        f"- Duplicate zone-month keys: **{duplicate_panel_keys}**",
        f"- Ready for HistoricalSequenceInputs: **{ready}**",
        "",
        "## Unavailable months",
        "",
        (
            ", ".join(f"`{month}`" for month in unavailable_in_scope)
            if unavailable_in_scope
            else "None."
        ),
        "",
        "## Parse failures",
        "",
        "```json",
        json.dumps(parse_failures, ensure_ascii=False, indent=2),
        "```",
        "",
        "## Temporal-leakage rule",
        "",
        "For a prediction node at month `t`, the loader must expose only memory "
        "months strictly earlier than `t`.",
        "",
    ]
    (
        args.output_dir / "historical_wastewater_memory_build_report.md"
    ).write_text("\n".join(report_lines), encoding="utf-8")

    print(f"Daily history: {daily_path}")
    print(f"Tract-month memory: {memory_parquet_path}")
    print(
        "Overall spatial duration coverage: "
        f"{overall_spatial_fraction:.6%}"
    )
    print(
        "Ready for HistoricalSequenceInputs: "
        f"{'YES' if ready else 'NO'}"
    )

    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
