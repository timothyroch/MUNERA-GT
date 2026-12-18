#!/usr/bin/env python3
"""
Inspect Montréal wastewater-overflow CSV inputs before temporal/spatial processing.

The script is intentionally inspection-only. It does not modify source files,
geocode sites, infer tract membership, or aggregate overflow observations.

Output
------
Exactly one consolidated CSV is written:

    wastewater_overflow_input_inspection.csv

The consolidated audit contains file metadata, schema checks, column profiles,
date coverage, site-identifier consistency, duplicate checks, numeric/boolean
quality checks, overflow and precipitation summaries, context-code frequencies,
spatial-localization readiness, issues, and the recommended next step.

Dependencies
------------
Python standard library only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, MutableMapping, Sequence

SCRIPT_VERSION = "1.0.0"
OUTPUT_FILENAME = "wastewater_overflow_input_inspection.csv"

EXPECTED_COLUMNS = [
    "OMAEU Valide",
    "Site OMAEU",
    "Site Secteur",
    "Site Id",
    "Site No",
    "Site Nom",
    "Date",
    "Non suivi",
    "Précipitations Hauteur",
    "Précipitations Type",
    "Surverses Durée",
    "Surverses Code contexte",
    "Donnée Rejet",
]

BOOLEAN_COLUMNS = ["OMAEU Valide", "Non suivi", "Donnée Rejet"]
NUMERIC_COLUMNS = ["Précipitations Hauteur", "Surverses Durée"]
SITE_COLUMNS = ["Site OMAEU", "Site Secteur", "Site Id", "Site No", "Site Nom"]

TRUE_VALUES = {"vrai", "true", "1", "oui", "yes", "y", "t"}
FALSE_VALUES = {"faux", "false", "0", "non", "no", "n", "f"}
NULL_VALUES = {"", "null", "none", "nan", "na", "n/a", "<na>"}

COORDINATE_PATTERNS = [
    re.compile(r"(^|[^a-z])(lat|latitude)([^a-z]|$)", re.I),
    re.compile(r"(^|[^a-z])(lon|lng|longitude)([^a-z]|$)", re.I),
    re.compile(r"(^|[^a-z])(x|xcoord|coordx|easting)([^a-z]|$)", re.I),
    re.compile(r"(^|[^a-z])(y|ycoord|coordy|northing)([^a-z]|$)", re.I),
    re.compile(r"geometry|geom|wkt|shape", re.I),
]


@dataclass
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
        if self.value is None:
            value = ""
        elif isinstance(self.value, bool):
            value = "True" if self.value else "False"
        else:
            value = str(self.value)
        details_json = json.dumps(
            dict(self.details or {}),
            ensure_ascii=False,
            sort_keys=True,
            default=str,
        )
        return [
            self.section,
            self.record_type,
            self.source_path,
            self.item,
            self.field,
            value,
            self.status,
            self.severity,
            details_json,
        ]


@dataclass
class NumericProfile:
    nonempty_count: int = 0
    parsed_count: int = 0
    invalid_count: int = 0
    missing_count: int = 0
    zero_count: int = 0
    positive_count: int = 0
    negative_count: int = 0
    values: list[float] = field(default_factory=list)
    invalid_examples: list[str] = field(default_factory=list)

    def add(self, raw: str) -> float | None:
        text = normalize_text(raw)
        if is_null(text):
            self.missing_count += 1
            return None
        self.nonempty_count += 1
        parsed = parse_number(text)
        if parsed is None:
            self.invalid_count += 1
            if len(self.invalid_examples) < 10:
                self.invalid_examples.append(text)
            return None
        self.parsed_count += 1
        self.values.append(parsed)
        if parsed < 0:
            self.negative_count += 1
        elif parsed == 0:
            self.zero_count += 1
        else:
            self.positive_count += 1
        return parsed


@dataclass
class BooleanProfile:
    missing_count: int = 0
    true_count: int = 0
    false_count: int = 0
    invalid_count: int = 0
    raw_values: Counter[str] = field(default_factory=Counter)
    invalid_examples: list[str] = field(default_factory=list)

    def add(self, raw: str) -> bool | None:
        text = normalize_text(raw)
        key = text.casefold()
        self.raw_values[text] += 1
        if key in NULL_VALUES:
            self.missing_count += 1
            return None
        if key in TRUE_VALUES:
            self.true_count += 1
            return True
        if key in FALSE_VALUES:
            self.false_count += 1
            return False
        self.invalid_count += 1
        if len(self.invalid_examples) < 10:
            self.invalid_examples.append(text)
        return None


@dataclass
class FileInspection:
    path: Path
    encoding: str
    delimiter: str
    headers: list[str]
    duplicate_headers: list[str]
    row_count: int = 0
    malformed_row_count: int = 0
    exact_duplicate_row_count: int = 0
    blank_row_count: int = 0
    checksum_sha256: str = ""
    size_bytes: int = 0
    inferred_year: int | None = None
    rows_outside_inferred_year: int = 0
    invalid_date_count: int = 0
    min_date: date | None = None
    max_date: date | None = None
    unique_dates: set[date] = field(default_factory=set)
    row_hashes: set[str] = field(default_factory=set)
    column_nonempty: Counter[str] = field(default_factory=Counter)
    column_missing: Counter[str] = field(default_factory=Counter)
    column_unique: MutableMapping[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    column_samples: MutableMapping[str, list[str]] = field(default_factory=lambda: defaultdict(list))
    boolean_profiles: MutableMapping[str, BooleanProfile] = field(
        default_factory=lambda: defaultdict(BooleanProfile)
    )
    numeric_profiles: MutableMapping[str, NumericProfile] = field(
        default_factory=lambda: defaultdict(NumericProfile)
    )
    categorical_counts: MutableMapping[str, Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    per_year_rows: Counter[int] = field(default_factory=Counter)
    per_month_rows: Counter[str] = field(default_factory=Counter)
    per_date_rows: Counter[str] = field(default_factory=Counter)
    site_identifiers: MutableMapping[str, set[str]] = field(
        default_factory=lambda: defaultdict(set)
    )
    site_date_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    site_dates: MutableMapping[str, set[date]] = field(default_factory=lambda: defaultdict(set))
    site_min_date: MutableMapping[str, date] = field(default_factory=dict)
    site_max_date: MutableMapping[str, date] = field(default_factory=dict)
    site_mapping_values: MutableMapping[str, MutableMapping[str, set[str]]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(set))
    )
    positive_duration_rows: int = 0
    positive_duration_with_blank_context: int = 0
    zero_duration_with_context: int = 0
    non_followed_rows: int = 0
    valid_omaeu_false_rows: int = 0
    rejected_data_rows: int = 0
    positive_duration_total: float = 0.0
    positive_duration_by_site: Counter[str] = field(default_factory=Counter)
    positive_duration_days_by_site: MutableMapping[str, set[date]] = field(
        default_factory=lambda: defaultdict(set)
    )


class InspectionError(RuntimeError):
    pass


def normalize_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).replace("\ufeff", "").replace("\u00a0", " ").strip()


def is_null(value: str) -> bool:
    return normalize_text(value).casefold() in NULL_VALUES


def parse_number(value: str) -> float | None:
    text = normalize_text(value)
    if is_null(text):
        return None
    text = text.replace(" ", "").replace("'", "")
    if text.endswith("%"):
        text = text[:-1]
    if "," in text and "." not in text:
        text = text.replace(",", ".")
    elif "," in text and "." in text:
        # Assume commas are thousands separators when both are present.
        text = text.replace(",", "")
    try:
        result = float(text)
    except ValueError:
        return None
    if not math.isfinite(result):
        return None
    return result


def parse_date_value(value: str) -> date | None:
    text = normalize_text(value)
    if is_null(text):
        return None
    formats = (
        "%Y-%m-%d",
        "%Y/%m/%d",
        "%d/%m/%Y",
        "%d-%m-%Y",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
    )
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    try:
        return datetime.fromisoformat(text).date()
    except ValueError:
        return None


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_encoding(path: Path) -> str:
    candidates = ("utf-8-sig", "utf-8", "cp1252", "latin-1")
    sample = path.read_bytes()[:262144]
    for encoding in candidates:
        try:
            sample.decode(encoding)
            return encoding
        except UnicodeDecodeError:
            continue
    return "latin-1"


def detect_delimiter(path: Path, encoding: str) -> str:
    with path.open("r", encoding=encoding, newline="") as handle:
        sample = handle.read(65536)
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
        return dialect.delimiter
    except csv.Error:
        first_line = sample.splitlines()[0] if sample.splitlines() else ""
        counts = {delimiter: first_line.count(delimiter) for delimiter in [",", ";", "\t", "|"]}
        return max(counts, key=counts.get) if counts else ","


def infer_year_from_filename(path: Path) -> int | None:
    matches = re.findall(r"(?:19|20)\d{2}", path.stem)
    if not matches:
        return None
    return int(matches[-1])


def find_csv_files(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() != ".csv":
            raise InspectionError(f"Input file is not a CSV: {input_path}")
        return [input_path.resolve()]
    if not input_path.exists():
        raise InspectionError(f"Input path does not exist: {input_path}")
    if not input_path.is_dir():
        raise InspectionError(f"Input path is neither a file nor a directory: {input_path}")
    iterator = input_path.rglob("*.csv") if recursive else input_path.glob("*.csv")
    files = sorted(path.resolve() for path in iterator if path.is_file())
    if not files:
        raise InspectionError(f"No CSV files found under: {input_path}")
    return files


def header_duplicates(headers: Sequence[str]) -> list[str]:
    counts = Counter(headers)
    return sorted(name for name, count in counts.items() if count > 1)


def row_digest(headers: Sequence[str], row: Mapping[str, str]) -> str:
    canonical = "\x1f".join(normalize_text(row.get(header, "")) for header in headers)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def primary_site_key(row: Mapping[str, str]) -> str:
    for column in ("Site OMAEU", "Site No", "Site Id", "Site Nom"):
        value = normalize_text(row.get(column, ""))
        if value:
            return f"{column}:{value}"
    return "UNRESOLVED_SITE"


def update_min_max(mapping_min: MutableMapping[str, date], mapping_max: MutableMapping[str, date], key: str, value: date) -> None:
    current_min = mapping_min.get(key)
    current_max = mapping_max.get(key)
    if current_min is None or value < current_min:
        mapping_min[key] = value
    if current_max is None or value > current_max:
        mapping_max[key] = value


def inspect_file(path: Path) -> FileInspection:
    encoding = detect_encoding(path)
    delimiter = detect_delimiter(path, encoding)
    inferred_year = infer_year_from_filename(path)

    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        try:
            raw_headers = next(reader)
        except StopIteration as exc:
            raise InspectionError(f"CSV is empty: {path}") from exc

    headers = [normalize_text(header) for header in raw_headers]
    inspection = FileInspection(
        path=path,
        encoding=encoding,
        delimiter=delimiter,
        headers=headers,
        duplicate_headers=header_duplicates(headers),
        checksum_sha256=sha256_file(path),
        size_bytes=path.stat().st_size,
        inferred_year=inferred_year,
    )

    with path.open("r", encoding=encoding, newline="") as handle:
        reader = csv.reader(handle, delimiter=delimiter)
        next(reader, None)
        for raw_row in reader:
            if not raw_row or all(is_null(value) for value in raw_row):
                inspection.blank_row_count += 1
                continue
            if len(raw_row) != len(headers):
                inspection.malformed_row_count += 1
                if len(raw_row) < len(headers):
                    raw_row = list(raw_row) + [""] * (len(headers) - len(raw_row))
                else:
                    raw_row = list(raw_row[: len(headers)])
            row = {headers[index]: normalize_text(raw_row[index]) for index in range(len(headers))}
            inspection.row_count += 1

            digest = row_digest(headers, row)
            if digest in inspection.row_hashes:
                inspection.exact_duplicate_row_count += 1
            else:
                inspection.row_hashes.add(digest)

            for column in headers:
                value = normalize_text(row.get(column, ""))
                if is_null(value):
                    inspection.column_missing[column] += 1
                else:
                    inspection.column_nonempty[column] += 1
                    if len(inspection.column_unique[column]) < 100000:
                        inspection.column_unique[column].add(value)
                    if value not in inspection.column_samples[column] and len(inspection.column_samples[column]) < 8:
                        inspection.column_samples[column].append(value)

            bool_values: dict[str, bool | None] = {}
            for column in BOOLEAN_COLUMNS:
                if column in headers:
                    bool_values[column] = inspection.boolean_profiles[column].add(row.get(column, ""))

            numeric_values: dict[str, float | None] = {}
            for column in NUMERIC_COLUMNS:
                if column in headers:
                    numeric_values[column] = inspection.numeric_profiles[column].add(row.get(column, ""))

            for column in ("Précipitations Type", "Surverses Code contexte"):
                if column in headers:
                    value = normalize_text(row.get(column, ""))
                    inspection.categorical_counts[column][value if value else "<blank>"] += 1

            parsed_date = parse_date_value(row.get("Date", "")) if "Date" in headers else None
            if parsed_date is None:
                inspection.invalid_date_count += 1
            else:
                inspection.unique_dates.add(parsed_date)
                inspection.per_year_rows[parsed_date.year] += 1
                inspection.per_month_rows[parsed_date.strftime("%Y-%m")] += 1
                inspection.per_date_rows[parsed_date.isoformat()] += 1
                if inspection.min_date is None or parsed_date < inspection.min_date:
                    inspection.min_date = parsed_date
                if inspection.max_date is None or parsed_date > inspection.max_date:
                    inspection.max_date = parsed_date
                if inferred_year is not None and parsed_date.year != inferred_year:
                    inspection.rows_outside_inferred_year += 1

            for column in SITE_COLUMNS:
                if column in headers:
                    value = normalize_text(row.get(column, ""))
                    if value:
                        inspection.site_identifiers[column].add(value)

            site_key = primary_site_key(row)
            if parsed_date is not None:
                date_text = parsed_date.isoformat()
                inspection.site_date_counts[(site_key, date_text)] += 1
                inspection.site_dates[site_key].add(parsed_date)
                update_min_max(inspection.site_min_date, inspection.site_max_date, site_key, parsed_date)

            # Map the most stable site key to all other site descriptors.
            if site_key != "UNRESOLVED_SITE":
                for column in SITE_COLUMNS:
                    value = normalize_text(row.get(column, ""))
                    if value:
                        inspection.site_mapping_values[site_key][column].add(value)

            duration = numeric_values.get("Surverses Durée")
            context = normalize_text(row.get("Surverses Code contexte", ""))
            if duration is not None:
                if duration > 0:
                    inspection.positive_duration_rows += 1
                    inspection.positive_duration_total += duration
                    inspection.positive_duration_by_site[site_key] += duration
                    if parsed_date is not None:
                        inspection.positive_duration_days_by_site[site_key].add(parsed_date)
                    if not context:
                        inspection.positive_duration_with_blank_context += 1
                elif duration == 0 and context:
                    inspection.zero_duration_with_context += 1

            if bool_values.get("Non suivi") is True:
                inspection.non_followed_rows += 1
            if bool_values.get("OMAEU Valide") is False:
                inspection.valid_omaeu_false_rows += 1
            if bool_values.get("Donnée Rejet") is True:
                inspection.rejected_data_rows += 1

    return inspection


def quantile(values: Sequence[float], probability: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * probability
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def number_summary(profile: NumericProfile) -> dict[str, Any]:
    values = profile.values
    return {
        "nonempty_count": profile.nonempty_count,
        "parsed_count": profile.parsed_count,
        "invalid_count": profile.invalid_count,
        "missing_count": profile.missing_count,
        "negative_count": profile.negative_count,
        "zero_count": profile.zero_count,
        "positive_count": profile.positive_count,
        "min": min(values) if values else None,
        "p10": quantile(values, 0.10),
        "median": statistics.median(values) if values else None,
        "mean": statistics.fmean(values) if values else None,
        "p90": quantile(values, 0.90),
        "max": max(values) if values else None,
        "sum": math.fsum(values) if values else None,
        "invalid_examples": profile.invalid_examples,
    }


def inclusive_days(start: date, end: date) -> int:
    return (end - start).days + 1


def missing_dates_between(observed: set[date], start: date, end: date, limit: int = 40) -> tuple[int, list[str]]:
    missing_count = 0
    examples: list[str] = []
    current = start
    while current <= end:
        if current not in observed:
            missing_count += 1
            if len(examples) < limit:
                examples.append(current.isoformat())
        current += timedelta(days=1)
    return missing_count, examples


def coordinate_columns(headers: Iterable[str]) -> list[str]:
    found: list[str] = []
    for header in headers:
        normalized = normalize_text(header)
        if any(pattern.search(normalized) for pattern in COORDINATE_PATTERNS):
            found.append(normalized)
    return sorted(set(found))


def add(rows: list[AuditRow], **kwargs: Any) -> None:
    rows.append(AuditRow(**kwargs))


def build_audit(files: Sequence[FileInspection], input_path: Path) -> list[AuditRow]:
    rows: list[AuditRow] = []
    all_headers = sorted({header for file in files for header in file.headers})
    total_rows = sum(file.row_count for file in files)
    total_size = sum(file.size_bytes for file in files)

    add(
        rows,
        section="run",
        record_type="script_metadata",
        item="overflow_input_inspection",
        field="script_version",
        value=SCRIPT_VERSION,
    )
    add(
        rows,
        section="run",
        record_type="script_metadata",
        source_path=str(input_path.resolve()),
        item="overflow_input_inspection",
        field="input_path",
        value=str(input_path.resolve()),
    )
    add(rows, section="run", record_type="summary", item="files", field="csv_file_count", value=len(files))
    add(rows, section="run", record_type="summary", item="files", field="total_rows", value=total_rows)
    add(rows, section="run", record_type="summary", item="files", field="total_size_bytes", value=total_size)

    issues: list[dict[str, Any]] = []

    for file in files:
        source = str(file.path)
        missing_expected = [column for column in EXPECTED_COLUMNS if column not in file.headers]
        unexpected = [column for column in file.headers if column not in EXPECTED_COLUMNS]
        schema_status = "pass" if not missing_expected and not file.duplicate_headers else "error"

        file_fields = {
            "size_bytes": file.size_bytes,
            "sha256": file.checksum_sha256,
            "encoding": file.encoding,
            "delimiter": repr(file.delimiter),
            "header_count": len(file.headers),
            "row_count": file.row_count,
            "blank_row_count": file.blank_row_count,
            "malformed_row_count": file.malformed_row_count,
            "exact_duplicate_row_count": file.exact_duplicate_row_count,
            "inferred_year_from_filename": file.inferred_year,
            "rows_outside_inferred_year": file.rows_outside_inferred_year,
        }
        for field_name, value in file_fields.items():
            add(
                rows,
                section="file",
                record_type="file_summary",
                source_path=source,
                item=file.path.name,
                field=field_name,
                value=value,
                status="pass" if field_name not in {"malformed_row_count", "exact_duplicate_row_count", "rows_outside_inferred_year"} or value == 0 else "review",
            )

        add(
            rows,
            section="schema",
            record_type="schema_check",
            source_path=source,
            item=file.path.name,
            field="headers",
            value="|".join(file.headers),
            status=schema_status,
            severity="error" if schema_status == "error" else "",
            details={
                "missing_expected_columns": missing_expected,
                "unexpected_columns": unexpected,
                "duplicate_headers": file.duplicate_headers,
            },
        )

        if missing_expected:
            issues.append({
                "severity": "error",
                "code": "missing_expected_columns",
                "source_path": source,
                "message": f"Missing expected columns: {missing_expected}",
            })
        if file.duplicate_headers:
            issues.append({
                "severity": "error",
                "code": "duplicate_headers",
                "source_path": source,
                "message": f"Duplicate headers: {file.duplicate_headers}",
            })
        if file.malformed_row_count:
            issues.append({
                "severity": "error",
                "code": "malformed_rows",
                "source_path": source,
                "message": f"{file.malformed_row_count} rows did not match the header width.",
            })
        if file.exact_duplicate_row_count:
            issues.append({
                "severity": "warning",
                "code": "exact_duplicate_rows",
                "source_path": source,
                "message": f"{file.exact_duplicate_row_count} exact duplicate data rows were found.",
            })
        if file.rows_outside_inferred_year:
            issues.append({
                "severity": "warning",
                "code": "rows_outside_filename_year",
                "source_path": source,
                "message": f"{file.rows_outside_inferred_year} rows have dates outside year {file.inferred_year}.",
            })

        for column in file.headers:
            unique_count = len(file.column_unique[column])
            add(
                rows,
                section="column_profile",
                record_type="column_summary",
                source_path=source,
                item=column,
                field="profile",
                value=unique_count,
                status="pass",
                details={
                    "nonempty_count": file.column_nonempty[column],
                    "missing_count": file.column_missing[column],
                    "unique_count_capped_at_100000": unique_count,
                    "sample_values": file.column_samples[column],
                },
            )

        for column, profile in file.boolean_profiles.items():
            add(
                rows,
                section="data_quality",
                record_type="boolean_profile",
                source_path=source,
                item=column,
                field="distribution",
                value=profile.invalid_count,
                status="pass" if profile.invalid_count == 0 else "error",
                severity="error" if profile.invalid_count else "",
                details={
                    "true_count": profile.true_count,
                    "false_count": profile.false_count,
                    "missing_count": profile.missing_count,
                    "invalid_count": profile.invalid_count,
                    "raw_values": dict(profile.raw_values),
                    "invalid_examples": profile.invalid_examples,
                },
            )
            if profile.invalid_count:
                issues.append({
                    "severity": "error",
                    "code": "invalid_boolean_values",
                    "source_path": source,
                    "message": f"Column {column!r} has {profile.invalid_count} unrecognized boolean values.",
                })

        for column, profile in file.numeric_profiles.items():
            summary = number_summary(profile)
            add(
                rows,
                section="data_quality",
                record_type="numeric_profile",
                source_path=source,
                item=column,
                field="distribution",
                value=profile.invalid_count,
                status="pass" if profile.invalid_count == 0 and profile.negative_count == 0 else "error",
                severity="error" if profile.invalid_count or profile.negative_count else "",
                details=summary,
            )
            if profile.invalid_count:
                issues.append({
                    "severity": "error",
                    "code": "invalid_numeric_values",
                    "source_path": source,
                    "message": f"Column {column!r} has {profile.invalid_count} unparseable non-empty values.",
                })
            if profile.negative_count:
                issues.append({
                    "severity": "error",
                    "code": "negative_measurements",
                    "source_path": source,
                    "message": f"Column {column!r} has {profile.negative_count} negative values.",
                })

        add(
            rows,
            section="dates",
            record_type="date_summary",
            source_path=source,
            item="Date",
            field="date_range",
            value=f"{file.min_date or ''}..{file.max_date or ''}",
            status="pass" if file.invalid_date_count == 0 and file.min_date is not None else "error",
            severity="error" if file.invalid_date_count or file.min_date is None else "",
            details={
                "invalid_date_count": file.invalid_date_count,
                "unique_date_count": len(file.unique_dates),
                "min_date": file.min_date,
                "max_date": file.max_date,
                "rows_by_year": dict(sorted(file.per_year_rows.items())),
            },
        )
        if file.invalid_date_count:
            issues.append({
                "severity": "error",
                "code": "invalid_dates",
                "source_path": source,
                "message": f"{file.invalid_date_count} rows have missing or unparseable dates.",
            })

        if file.min_date is not None and file.max_date is not None:
            missing_count, examples = missing_dates_between(file.unique_dates, file.min_date, file.max_date)
            add(
                rows,
                section="dates",
                record_type="calendar_coverage",
                source_path=source,
                item="Date",
                field="missing_calendar_dates_in_file_range",
                value=missing_count,
                status="pass" if missing_count == 0 else "review",
                severity="info" if missing_count else "",
                details={
                    "inclusive_calendar_days": inclusive_days(file.min_date, file.max_date),
                    "missing_date_examples": examples,
                    "note": "Missing overall dates are informational because site monitoring may not cover identical active periods.",
                },
            )

        for month, count in sorted(file.per_month_rows.items()):
            add(
                rows,
                section="dates",
                record_type="monthly_row_count",
                source_path=source,
                item=month,
                field="row_count",
                value=count,
            )

        for column in SITE_COLUMNS:
            if column in file.headers:
                add(
                    rows,
                    section="sites",
                    record_type="site_identifier_summary",
                    source_path=source,
                    item=column,
                    field="unique_count",
                    value=len(file.site_identifiers[column]),
                    status="pass" if file.column_missing[column] == 0 else "review",
                    severity="warning" if file.column_missing[column] else "",
                    details={"missing_count": file.column_missing[column]},
                )

        duplicate_site_dates = {
            f"{site}|{date_text}": count
            for (site, date_text), count in file.site_date_counts.items()
            if count > 1
        }
        add(
            rows,
            section="sites",
            record_type="site_date_uniqueness",
            source_path=source,
            item="site_date",
            field="duplicate_site_date_keys",
            value=len(duplicate_site_dates),
            status="pass" if not duplicate_site_dates else "error",
            severity="error" if duplicate_site_dates else "",
            details={
                "duplicate_row_count_beyond_first": sum(count - 1 for count in duplicate_site_dates.values()),
                "examples": dict(list(sorted(duplicate_site_dates.items()))[:25]),
            },
        )
        if duplicate_site_dates:
            issues.append({
                "severity": "error",
                "code": "duplicate_site_date",
                "source_path": source,
                "message": f"{len(duplicate_site_dates)} site-date keys occur more than once.",
            })

        inconsistent_sites: dict[str, dict[str, list[str]]] = {}
        for site_key, mappings in file.site_mapping_values.items():
            inconsistent_fields = {
                column: sorted(values)
                for column, values in mappings.items()
                if len(values) > 1
            }
            if inconsistent_fields:
                inconsistent_sites[site_key] = inconsistent_fields
        add(
            rows,
            section="sites",
            record_type="site_mapping_consistency",
            source_path=source,
            item="site_identifiers",
            field="inconsistent_site_keys",
            value=len(inconsistent_sites),
            status="pass" if not inconsistent_sites else "warning",
            severity="warning" if inconsistent_sites else "",
            details={"examples": dict(list(sorted(inconsistent_sites.items()))[:25])},
        )
        if inconsistent_sites:
            issues.append({
                "severity": "warning",
                "code": "site_identifier_inconsistency",
                "source_path": source,
                "message": f"{len(inconsistent_sites)} primary site keys map to multiple descriptor values.",
            })

        missing_within_active_ranges = 0
        sites_with_gaps = 0
        gap_examples: dict[str, Any] = {}
        for site_key, observed_dates in file.site_dates.items():
            start = file.site_min_date[site_key]
            end = file.site_max_date[site_key]
            missing_count, examples = missing_dates_between(observed_dates, start, end, limit=10)
            if missing_count:
                sites_with_gaps += 1
                missing_within_active_ranges += missing_count
                if len(gap_examples) < 20:
                    gap_examples[site_key] = {
                        "active_start": start.isoformat(),
                        "active_end": end.isoformat(),
                        "missing_count": missing_count,
                        "examples": examples,
                    }
        add(
            rows,
            section="sites",
            record_type="site_daily_continuity",
            source_path=source,
            item="site_active_ranges",
            field="sites_with_internal_date_gaps",
            value=sites_with_gaps,
            status="pass" if sites_with_gaps == 0 else "review",
            severity="info" if sites_with_gaps else "",
            details={
                "total_missing_site_days_within_observed_active_ranges": missing_within_active_ranges,
                "examples": gap_examples,
                "note": "Gaps are not automatically errors; they may reflect monitoring activation, deactivation, or publication rules.",
            },
        )

        activity_details = {
            "positive_duration_rows": file.positive_duration_rows,
            "positive_duration_total_raw_units": file.positive_duration_total,
            "positive_duration_with_blank_context": file.positive_duration_with_blank_context,
            "zero_duration_with_nonblank_context": file.zero_duration_with_context,
            "non_followed_rows": file.non_followed_rows,
            "omaeu_invalid_rows": file.valid_omaeu_false_rows,
            "rejected_data_rows": file.rejected_data_rows,
            "duration_unit": "unresolved_from_csv_schema",
        }
        add(
            rows,
            section="overflow_activity",
            record_type="overflow_summary",
            source_path=source,
            item="Surverses Durée",
            field="positive_duration_rows",
            value=file.positive_duration_rows,
            status="review" if file.positive_duration_with_blank_context else "pass",
            severity="warning" if file.positive_duration_with_blank_context else "",
            details=activity_details,
        )
        if file.positive_duration_with_blank_context:
            issues.append({
                "severity": "warning",
                "code": "positive_duration_blank_context",
                "source_path": source,
                "message": f"{file.positive_duration_with_blank_context} positive-duration rows have a blank context code.",
            })
        if file.non_followed_rows:
            issues.append({
                "severity": "info",
                "code": "non_followed_rows",
                "source_path": source,
                "message": f"{file.non_followed_rows} rows are marked Non suivi=VRAI.",
            })
        if file.valid_omaeu_false_rows:
            issues.append({
                "severity": "warning",
                "code": "invalid_omaeu_rows",
                "source_path": source,
                "message": f"{file.valid_omaeu_false_rows} rows are marked OMAEU Valide=FAUX.",
            })
        if file.rejected_data_rows:
            issues.append({
                "severity": "warning",
                "code": "rejected_data_rows",
                "source_path": source,
                "message": f"{file.rejected_data_rows} rows are marked Donnée Rejet=VRAI.",
            })

        for site_key, total_duration in file.positive_duration_by_site.most_common():
            add(
                rows,
                section="overflow_activity",
                record_type="site_overflow_activity",
                source_path=source,
                item=site_key,
                field="positive_duration_total_raw_units",
                value=total_duration,
                details={
                    "positive_duration_day_count": len(file.positive_duration_days_by_site[site_key]),
                },
            )

        for column in ("Précipitations Type", "Surverses Code contexte"):
            if column in file.headers:
                for category, count in file.categorical_counts[column].most_common():
                    add(
                        rows,
                        section="context_codes" if column == "Surverses Code contexte" else "precipitation",
                        record_type="category_frequency",
                        source_path=source,
                        item=column,
                        field=category,
                        value=count,
                    )

    # Cross-file checks.
    combined_site_dates: Counter[tuple[str, str]] = Counter()
    combined_years: Counter[int] = Counter()
    combined_months: Counter[str] = Counter()
    combined_contexts: Counter[str] = Counter()
    combined_precip_types: Counter[str] = Counter()
    combined_headers = set(all_headers)
    for file in files:
        combined_site_dates.update(file.site_date_counts)
        combined_years.update(file.per_year_rows)
        combined_months.update(file.per_month_rows)
        combined_contexts.update(file.categorical_counts.get("Surverses Code contexte", Counter()))
        combined_precip_types.update(file.categorical_counts.get("Précipitations Type", Counter()))

    cross_file_duplicates = {
        f"{site}|{date_text}": count
        for (site, date_text), count in combined_site_dates.items()
        if count > 1
    }
    add(
        rows,
        section="combined",
        record_type="cross_file_site_date_uniqueness",
        item="site_date",
        field="duplicate_site_date_keys",
        value=len(cross_file_duplicates),
        status="pass" if not cross_file_duplicates else "error",
        severity="error" if cross_file_duplicates else "",
        details={
            "duplicates_beyond_first": sum(count - 1 for count in cross_file_duplicates.values()),
            "examples": dict(list(sorted(cross_file_duplicates.items()))[:25]),
        },
    )
    if cross_file_duplicates:
        issues.append({
            "severity": "error",
            "code": "cross_file_duplicate_site_date",
            "source_path": "",
            "message": f"{len(cross_file_duplicates)} site-date keys are duplicated across the inspected file set.",
        })

    add(
        rows,
        section="combined",
        record_type="temporal_coverage",
        item="all_files",
        field="rows_by_year",
        value="|".join(f"{year}:{count}" for year, count in sorted(combined_years.items())),
        details={"rows_by_month": dict(sorted(combined_months.items()))},
    )

    coords = coordinate_columns(combined_headers)
    spatial_ready = bool(coords)
    add(
        rows,
        section="spatial_localization",
        record_type="coordinate_field_check",
        item="all_files",
        field="coordinate_columns",
        value="|".join(coords),
        status="pass" if spatial_ready else "unresolved",
        severity="warning" if not spatial_ready else "",
        details={
            "ready_for_direct_spatial_assignment": spatial_ready,
            "note": (
                "Coordinate/geometry-like columns were detected; their values and CRS still require validation."
                if spatial_ready
                else "No coordinate or geometry field was detected. Site-to-census-tract assignment cannot be performed from these CSVs alone."
            ),
        },
    )
    if not spatial_ready:
        issues.append({
            "severity": "warning",
            "code": "site_coordinates_missing",
            "source_path": "",
            "message": "No coordinate or geometry column was found; a reliable site-location source is required for tract-level features.",
        })

    required_schema_present = all(column in combined_headers for column in EXPECTED_COLUMNS)
    no_schema_errors = not any(issue["severity"] == "error" for issue in issues)
    duration_parseable = all(
        file.numeric_profiles.get("Surverses Durée", NumericProfile()).invalid_count == 0
        for file in files
    )
    dates_parseable = all(file.invalid_date_count == 0 and file.min_date is not None for file in files)
    site_id_present = all("Site OMAEU" in file.headers or "Site No" in file.headers for file in files)
    ready_for_temporal_aggregation = (
        required_schema_present
        and no_schema_errors
        and duration_parseable
        and dates_parseable
        and site_id_present
    )

    for issue in issues:
        add(
            rows,
            section="issues",
            record_type="issue",
            source_path=issue["source_path"],
            item=issue["code"],
            field="message",
            value=issue["message"],
            status="open",
            severity=issue["severity"],
        )

    severity_counts = Counter(issue["severity"] for issue in issues)
    add(
        rows,
        section="conclusion",
        record_type="readiness",
        item="temporal_processing",
        field="ready_for_temporal_aggregation",
        value=ready_for_temporal_aggregation,
        status="pass" if ready_for_temporal_aggregation else "blocked",
        severity="error" if not ready_for_temporal_aggregation else "",
        details={
            "required_schema_present": required_schema_present,
            "dates_parseable": dates_parseable,
            "duration_parseable": duration_parseable,
            "site_identifier_present": site_id_present,
            "error_issue_count": severity_counts.get("error", 0),
            "warning_issue_count": severity_counts.get("warning", 0),
            "info_issue_count": severity_counts.get("info", 0),
        },
    )
    add(
        rows,
        section="conclusion",
        record_type="readiness",
        item="spatial_processing",
        field="ready_for_direct_tract_assignment",
        value=spatial_ready,
        status="pass" if spatial_ready else "blocked",
        severity="warning" if not spatial_ready else "",
        details={"coordinate_columns": coords},
    )

    if not ready_for_temporal_aggregation:
        next_step = "Resolve the error-level schema, date, numeric, or duplicate-key issues recorded in this audit before aggregation."
    elif not spatial_ready:
        next_step = (
            "Download the remaining annual CSVs covering the benchmark period, confirm the duration/context semantics from the data dictionary, "
            "and obtain a reliable site-coordinate or site-geometry table before building tract-month features."
        )
    else:
        next_step = (
            "Validate the detected coordinate fields and CRS, download the remaining benchmark-overlap years, then build controlled site-month and tract-month aggregations with lagged-feature variants."
        )
    add(
        rows,
        section="conclusion",
        record_type="next_step",
        item="overflow_pipeline",
        field="recommended_next_step",
        value=next_step,
        status="ready" if ready_for_temporal_aggregation else "blocked",
    )

    return rows


def write_audit(rows: Sequence[AuditRow], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow([
            "section",
            "record_type",
            "source_path",
            "item",
            "field",
            "value",
            "status",
            "severity",
            "details_json",
        ])
        for row in rows:
            writer.writerow(row.to_csv_row())
    os.replace(temp_path, output_path)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Inspect Montréal wastewater-overflow CSV files and write one consolidated audit CSV."
    )
    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="A CSV file or a directory containing annual overflow CSV files.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="Directory in which the single consolidated audit CSV will be written.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Search recursively when --input is a directory.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    output_path = args.output_dir.resolve() / OUTPUT_FILENAME
    try:
        files = find_csv_files(args.input, recursive=args.recursive)
        print(f"Running Montréal wastewater-overflow inspector v{SCRIPT_VERSION}")
        print(f"CSV files discovered: {len(files)}")
        inspections: list[FileInspection] = []
        for index, path in enumerate(files, start=1):
            print(f"[{index}/{len(files)}] Inspecting {path}")
            inspections.append(inspect_file(path))
        audit_rows = build_audit(inspections, args.input)
        write_audit(audit_rows, output_path)
    except Exception as exc:
        # Preserve one shareable output even when a runtime error occurs after argument parsing.
        fatal_rows = [
            AuditRow(
                section="run",
                record_type="fatal_error",
                source_path=str(args.input.resolve()),
                item="overflow_input_inspection",
                field="exception",
                value=f"{type(exc).__name__}: {exc}",
                status="failed",
                severity="error",
                details={"script_version": SCRIPT_VERSION},
            )
        ]
        try:
            write_audit(fatal_rows, output_path)
            print(f"Fatal error. Audit written to: {output_path}", file=sys.stderr)
        except Exception:
            pass
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"Inspection complete: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
