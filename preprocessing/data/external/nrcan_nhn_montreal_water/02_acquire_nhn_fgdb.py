#!/usr/bin/env python3
"""Acquire and inventory official NHN File Geodatabase packages.

This stage consumes the fail-closed manifest produced by:

    data/external/nrcan_nhn_montreal_water/01_select_nhn_work_units.py

For every manifest row, the script requires:

- ``download_ready`` to be true;
- a unique work-unit code;
- an accepted exact-resolution status;
- an HTTPS URL under the official Natural Resources Canada NHN FGDB path;
- a ZIP filename matching the URL basename;
- a destination below ``raw/downloaded_work_units``.

The script then:

1. retrieves HTTP metadata when available;
2. downloads each archive through a temporary ``.part`` file;
3. resumes a partial download only when the server accepts byte ranges;
4. atomically installs the completed archive;
5. validates the ZIP structure, CRCs, member paths, member count, total
   uncompressed size, and compression ratios;
6. safely extracts into a temporary directory and atomically installs the
   extracted package;
7. discovers File Geodatabase directories;
8. inventories every layer through Pyogrio or Fiona;
9. writes a machine-readable audit, a layer inventory, and a Markdown report.

The script never modifies the NHN work-unit selection outputs and does not
prepare or clip water polygons. That belongs to the following stage.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import stat
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Iterable, Mapping

try:
    import pandas as pd
except ImportError as error:
    raise SystemExit(
        "Missing dependency: pandas is required to read the acquisition "
        "manifest and write the layer inventory."
    ) from error


SCRIPT_NAME = "02_acquire_nhn_fgdb.py"
SCRIPT_VERSION = "1.0.0"

DATASET_ROOT = Path("data/external/nrcan_nhn_montreal_water")
DEFAULT_MANIFEST = (
    DATASET_ROOT
    / "output"
    / "work_unit_selection"
    / "nhn_fgdb_download_manifest.csv"
)
DEFAULT_OUTPUT_DIR = DATASET_ROOT / "output" / "acquisition"

DEFAULT_TIMEOUT_SECONDS = 60.0
DEFAULT_CHUNK_SIZE_BYTES = 8 * 1024 * 1024
DEFAULT_MAX_ZIP_MEMBERS = 100_000
DEFAULT_MAX_UNCOMPRESSED_BYTES = 50 * 1024**3
DEFAULT_MAX_MEMBER_COMPRESSION_RATIO = 1_000.0

OFFICIAL_HOST = "ftp.maps.canada.ca"
OFFICIAL_PATH_PREFIX = (
    "/pub/nrcan_rncan/vector/geobase_nhn_rhn/gdb_en/"
)
ACCEPTED_RESOLUTION_STATUSES = {
    "resolved_exact_unique",
    "resolved_unique_index_zip_url",
}

LAYER_INVENTORY_FILENAME = "nhn_fgdb_layer_inventory.csv"
AUDIT_FILENAME = "nhn_fgdb_acquisition_audit.json"
REPORT_FILENAME = "nhn_fgdb_acquisition_report.md"


class AcquisitionError(RuntimeError):
    """Raised when the NHN acquisition contract cannot be satisfied."""


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download, validate, safely extract, and inventory exact official "
            "NHN FGDB packages."
        )
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"FGDB download manifest. Default: {DEFAULT_MANIFEST}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Audit and inventory directory. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=f"HTTP timeout. Default: {DEFAULT_TIMEOUT_SECONDS}",
    )
    parser.add_argument(
        "--chunk-size-bytes",
        type=int,
        default=DEFAULT_CHUNK_SIZE_BYTES,
        help=f"Streaming download chunk size. Default: {DEFAULT_CHUNK_SIZE_BYTES}",
    )
    parser.add_argument(
        "--max-zip-members",
        type=int,
        default=DEFAULT_MAX_ZIP_MEMBERS,
        help=(
            "Maximum permitted number of ZIP members. "
            f"Default: {DEFAULT_MAX_ZIP_MEMBERS:,}"
        ),
    )
    parser.add_argument(
        "--max-uncompressed-bytes",
        type=int,
        default=DEFAULT_MAX_UNCOMPRESSED_BYTES,
        help=(
            "Maximum permitted total uncompressed size per archive. "
            f"Default: {DEFAULT_MAX_UNCOMPRESSED_BYTES:,}"
        ),
    )
    parser.add_argument(
        "--max-member-compression-ratio",
        type=float,
        default=DEFAULT_MAX_MEMBER_COMPRESSION_RATIO,
        help=(
            "Maximum permitted uncompressed/compressed ratio for one member. "
            f"Default: {DEFAULT_MAX_MEMBER_COMPRESSION_RATIO}"
        ),
    )
    parser.add_argument(
        "--user-agent",
        default=(
            "VILLE_AI-NHN-FGDB-acquisition/"
            f"{SCRIPT_VERSION} (+research data acquisition)"
        ),
        help="HTTP User-Agent.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Discard any partial download rather than attempting HTTP Range resume.",
    )
    parser.add_argument(
        "--skip-head",
        action="store_true",
        help="Skip the optional HTTP HEAD metadata request.",
    )
    parser.add_argument(
        "--overwrite-download",
        action="store_true",
        help="Redownload archives even when a valid local ZIP already exists.",
    )
    parser.add_argument(
        "--overwrite-extraction",
        action="store_true",
        help="Replace already extracted package directories.",
    )
    parser.add_argument(
        "--overwrite-outputs",
        action="store_true",
        help="Replace the acquisition audit, report, and inventory.",
    )
    return parser.parse_args()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        try:
            return value.item()
        except (ValueError, AttributeError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def canonical_text(value: Any) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    if text.casefold() in {"", "nan", "none", "null"}:
        return ""
    return text


def parse_boolean(value: Any, field_name: str) -> bool:
    text = canonical_text(value).casefold()
    if text in {"true", "1", "yes", "y"}:
        return True
    if text in {"false", "0", "no", "n"}:
        return False
    raise AcquisitionError(
        f"Manifest field {field_name!r} contains an invalid boolean value: {value!r}"
    )


def ensure_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{label} does not exist: {path}")


def prepare_outputs(
    output_dir: Path,
    overwrite: bool,
) -> dict[str, Path]:
    outputs = {
        "inventory": output_dir / LAYER_INVENTORY_FILENAME,
        "audit": output_dir / AUDIT_FILENAME,
        "report": output_dir / REPORT_FILENAME,
    }
    existing = [path for path in outputs.values() if path.exists()]
    if existing and not overwrite:
        raise FileExistsError(
            "Acquisition outputs already exist. Re-run with "
            "--overwrite-outputs to replace them:\n- "
            + "\n- ".join(str(path) for path in existing)
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    return outputs


def path_is_within(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def validate_official_url(url: str, expected_filename: str) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.casefold() != "https":
        raise AcquisitionError(f"Download URL must use HTTPS: {url}")
    if parsed.hostname != OFFICIAL_HOST:
        raise AcquisitionError(
            f"Download URL host must be {OFFICIAL_HOST!r}: {url}"
        )
    if not parsed.path.startswith(OFFICIAL_PATH_PREFIX):
        raise AcquisitionError(
            "Download URL is outside the accepted official NHN FGDB path: "
            f"{url}"
        )
    if parsed.query or parsed.fragment:
        raise AcquisitionError(
            f"Download URL must not include a query or fragment: {url}"
        )

    url_filename = urllib.parse.unquote(Path(parsed.path).name)
    if url_filename != expected_filename:
        raise AcquisitionError(
            "Manifest package_filename does not match the URL basename: "
            f"{expected_filename!r} versus {url_filename!r}"
        )
    if not expected_filename.casefold().endswith(".zip"):
        raise AcquisitionError(
            f"Package filename must end in .zip: {expected_filename}"
        )
    if not re.fullmatch(
        r"nhn_rhn_[0-9a-z]+_gdb_en\.zip",
        expected_filename.casefold(),
    ):
        raise AcquisitionError(
            "Package filename does not match the expected official English "
            f"NHN FGDB pattern: {expected_filename}"
        )

    return {
        "scheme": parsed.scheme,
        "host": parsed.hostname,
        "path": parsed.path,
        "filename": url_filename,
        "official_contract_passed": True,
    }


def load_manifest(
    manifest_path: Path,
    dataset_root: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    ensure_file(manifest_path, "FGDB acquisition manifest")
    frame = pd.read_csv(
        manifest_path,
        dtype=str,
        keep_default_na=False,
    )

    required_columns = {
        "work_unit_code",
        "package_filename",
        "download_url",
        "resolution_status",
        "download_ready",
        "destination_relative_path",
    }
    missing = sorted(required_columns - set(frame.columns))
    if missing:
        raise AcquisitionError(
            f"Manifest is missing required columns: {missing}"
        )
    if frame.empty:
        raise AcquisitionError("Manifest contains no package rows.")

    records: list[dict[str, Any]] = []
    seen_work_units: set[str] = set()
    seen_destinations: set[Path] = set()
    seen_urls: set[str] = set()

    required_download_root = (
        dataset_root / "raw" / "downloaded_work_units"
    ).resolve()

    for row_number, (_, row) in enumerate(frame.iterrows(), start=2):
        work_unit_code = canonical_text(row["work_unit_code"])
        filename = canonical_text(row["package_filename"])
        url = canonical_text(row["download_url"])
        resolution_status = canonical_text(row["resolution_status"])
        download_ready = parse_boolean(
            row["download_ready"],
            "download_ready",
        )
        destination_relative = canonical_text(
            row["destination_relative_path"]
        )

        if not work_unit_code:
            raise AcquisitionError(
                f"Manifest row {row_number} has an empty work_unit_code."
            )
        if work_unit_code in seen_work_units:
            raise AcquisitionError(
                f"Duplicate work_unit_code in manifest: {work_unit_code}"
            )
        seen_work_units.add(work_unit_code)

        if not download_ready:
            raise AcquisitionError(
                f"Manifest row for {work_unit_code} is not download-ready."
            )
        if resolution_status not in ACCEPTED_RESOLUTION_STATUSES:
            raise AcquisitionError(
                f"Manifest row for {work_unit_code} has unaccepted "
                f"resolution_status={resolution_status!r}."
            )
        if not filename or not url or not destination_relative:
            raise AcquisitionError(
                f"Manifest row for {work_unit_code} has an empty required field."
            )

        official_url = validate_official_url(url, filename)
        if url in seen_urls:
            raise AcquisitionError(f"Duplicate download URL in manifest: {url}")
        seen_urls.add(url)

        relative_path = Path(destination_relative)
        if relative_path.is_absolute():
            raise AcquisitionError(
                f"destination_relative_path must be relative: {relative_path}"
            )
        destination = (dataset_root / relative_path).resolve()
        if not path_is_within(destination, required_download_root):
            raise AcquisitionError(
                "Manifest destination must remain below "
                f"{required_download_root}: {destination}"
            )
        if destination.name != filename:
            raise AcquisitionError(
                "Manifest destination basename does not match package_filename: "
                f"{destination.name!r} versus {filename!r}"
            )
        if destination in seen_destinations:
            raise AcquisitionError(
                f"Duplicate destination in manifest: {destination}"
            )
        seen_destinations.add(destination)

        records.append(
            {
                "manifest_row_number": row_number,
                "work_unit_code": work_unit_code,
                "package_filename": filename,
                "download_url": url,
                "resolution_status": resolution_status,
                "download_ready": download_ready,
                "destination_relative_path": destination_relative,
                "archive_path": destination,
                "extraction_path": destination.with_suffix(""),
                "official_url_validation": official_url,
            }
        )

    return frame, records


def request_headers(
    url: str,
    *,
    method: str,
    timeout_seconds: float,
    user_agent: str,
    range_start: int | None = None,
) -> urllib.response.addinfourl:
    headers = {
        "User-Agent": user_agent,
        "Accept": "*/*",
    }
    if range_start is not None:
        headers["Range"] = f"bytes={range_start}-"
    request = urllib.request.Request(
        url,
        headers=headers,
        method=method,
    )
    return urllib.request.urlopen(request, timeout=timeout_seconds)


def normalized_http_headers(
    response: urllib.response.addinfourl,
) -> dict[str, str]:
    return {
        str(key).casefold(): str(value)
        for key, value in response.headers.items()
    }


def parse_content_length(headers: Mapping[str, str]) -> int | None:
    value = headers.get("content-length")
    if value is None:
        return None
    try:
        parsed = int(value)
    except ValueError:
        return None
    return parsed if parsed >= 0 else None


def retrieve_head_metadata(
    url: str,
    *,
    timeout_seconds: float,
    user_agent: str,
    skip: bool,
) -> dict[str, Any]:
    if skip:
        return {
            "attempted": False,
            "succeeded": False,
            "reason": "explicitly_skipped",
        }

    try:
        with request_headers(
            url,
            method="HEAD",
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
        ) as response:
            headers = normalized_http_headers(response)
            return {
                "attempted": True,
                "succeeded": True,
                "status": getattr(response, "status", None),
                "final_url": response.geturl(),
                "headers": headers,
                "content_length_bytes": parse_content_length(headers),
                "etag": headers.get("etag"),
                "last_modified": headers.get("last-modified"),
                "accept_ranges": headers.get("accept-ranges"),
                "content_type": headers.get("content-type"),
            }
    except Exception as error:
        return {
            "attempted": True,
            "succeeded": False,
            "error_type": type(error).__name__,
            "error": str(error),
        }


def download_archive(
    *,
    url: str,
    destination: Path,
    timeout_seconds: float,
    chunk_size_bytes: int,
    user_agent: str,
    expected_content_length: int | None,
    no_resume: bool,
    overwrite: bool,
) -> dict[str, Any]:
    destination.parent.mkdir(parents=True, exist_ok=True)
    part_path = destination.with_name(destination.name + ".part")

    if destination.exists() and not overwrite:
        return {
            "action": "reused_existing_archive",
            "archive_path": str(destination),
            "archive_size_bytes": destination.stat().st_size,
            "archive_sha256": sha256_file(destination),
            "part_path": str(part_path),
            "resumed_from_bytes": 0,
            "http_status": None,
            "response_headers": {},
            "started_at_utc": None,
            "finished_at_utc": None,
        }

    if overwrite and destination.exists():
        destination.unlink()
    if no_resume and part_path.exists():
        part_path.unlink()

    resume_from = part_path.stat().st_size if part_path.exists() else 0
    started_at = utc_now()
    response_headers: dict[str, str] = {}
    http_status: int | None = None
    effective_resume = 0

    try:
        response = request_headers(
            url,
            method="GET",
            timeout_seconds=timeout_seconds,
            user_agent=user_agent,
            range_start=resume_from if resume_from > 0 else None,
        )
    except urllib.error.HTTPError as error:
        if resume_from > 0 and error.code == 416:
            part_path.unlink(missing_ok=True)
            resume_from = 0
            response = request_headers(
                url,
                method="GET",
                timeout_seconds=timeout_seconds,
                user_agent=user_agent,
            )
        else:
            raise

    with response:
        http_status = getattr(response, "status", None)
        response_headers = normalized_http_headers(response)

        append_mode = resume_from > 0 and http_status == 206
        if resume_from > 0 and not append_mode:
            part_path.unlink(missing_ok=True)
            resume_from = 0

        effective_resume = resume_from if append_mode else 0
        mode = "ab" if append_mode else "wb"
        with part_path.open(mode) as target:
            while True:
                chunk = response.read(chunk_size_bytes)
                if not chunk:
                    break
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())

    observed_size = part_path.stat().st_size
    response_length = parse_content_length(response_headers)
    if http_status == 206 and response_length is not None:
        expected_total_from_response = effective_resume + response_length
    else:
        expected_total_from_response = response_length

    length_candidates = [
        value
        for value in (
            expected_content_length,
            expected_total_from_response,
        )
        if value is not None
    ]
    for expected in length_candidates:
        if observed_size != expected:
            raise AcquisitionError(
                f"Downloaded size mismatch for {url}: expected {expected:,} "
                f"bytes, observed {observed_size:,} bytes. Partial file kept "
                f"at {part_path}."
            )

    os.replace(part_path, destination)
    finished_at = utc_now()

    return {
        "action": (
            "resumed_and_downloaded"
            if effective_resume > 0
            else "downloaded"
        ),
        "archive_path": str(destination),
        "archive_size_bytes": destination.stat().st_size,
        "archive_sha256": sha256_file(destination),
        "part_path": str(part_path),
        "resumed_from_bytes": effective_resume,
        "http_status": http_status,
        "response_headers": response_headers,
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
    }


def zip_member_is_symlink(member: zipfile.ZipInfo) -> bool:
    unix_mode = (member.external_attr >> 16) & 0xFFFF
    return stat.S_IFMT(unix_mode) == stat.S_IFLNK


def validate_zip_member_path(member_name: str) -> PurePosixPath:
    normalized_name = member_name.replace("\\", "/")
    path = PurePosixPath(normalized_name)

    if not normalized_name or normalized_name.startswith("/"):
        raise AcquisitionError(
            f"ZIP contains an invalid absolute or empty member path: {member_name!r}"
        )
    if re.match(r"^[A-Za-z]:", normalized_name):
        raise AcquisitionError(
            f"ZIP contains a Windows absolute member path: {member_name!r}"
        )
    if any(part in {"", ".", ".."} for part in path.parts):
        raise AcquisitionError(
            f"ZIP contains an unsafe member path: {member_name!r}"
        )
    return path


def validate_zip_archive(
    archive_path: Path,
    *,
    max_members: int,
    max_uncompressed_bytes: int,
    max_member_compression_ratio: float,
) -> dict[str, Any]:
    ensure_file(archive_path, "Downloaded NHN archive")

    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            members = archive.infolist()
            if not members:
                raise AcquisitionError(
                    f"ZIP archive contains no members: {archive_path}"
                )
            if len(members) > max_members:
                raise AcquisitionError(
                    f"ZIP member count {len(members):,} exceeds the limit "
                    f"{max_members:,}: {archive_path}"
                )

            total_uncompressed = 0
            total_compressed = 0
            largest_member = 0
            maximum_ratio = 0.0
            gdb_member_count = 0

            for member in members:
                validate_zip_member_path(member.filename)
                if zip_member_is_symlink(member):
                    raise AcquisitionError(
                        f"ZIP contains a symbolic link: {member.filename}"
                    )

                total_uncompressed += int(member.file_size)
                total_compressed += int(member.compress_size)
                largest_member = max(largest_member, int(member.file_size))

                if member.compress_size == 0:
                    ratio = (
                        math.inf if member.file_size > 0 else 1.0
                    )
                else:
                    ratio = member.file_size / member.compress_size
                maximum_ratio = max(maximum_ratio, ratio)

                if (
                    member.file_size > 0
                    and ratio > max_member_compression_ratio
                ):
                    raise AcquisitionError(
                        "ZIP member compression ratio exceeds the configured "
                        f"limit: {member.filename} has ratio {ratio:.2f}."
                    )

                if any(
                    part.casefold().endswith(".gdb")
                    for part in PurePosixPath(
                        member.filename.replace("\\", "/")
                    ).parts
                ):
                    gdb_member_count += 1

            if total_uncompressed > max_uncompressed_bytes:
                raise AcquisitionError(
                    f"ZIP uncompressed size {total_uncompressed:,} exceeds "
                    f"the limit {max_uncompressed_bytes:,}: {archive_path}"
                )
            if gdb_member_count == 0:
                raise AcquisitionError(
                    f"ZIP contains no File Geodatabase members: {archive_path}"
                )

            bad_member = archive.testzip()
            if bad_member is not None:
                raise AcquisitionError(
                    f"ZIP CRC validation failed at member: {bad_member}"
                )

            return {
                "zip_valid": True,
                "member_count": len(members),
                "gdb_member_count": gdb_member_count,
                "total_uncompressed_bytes": total_uncompressed,
                "total_compressed_bytes": total_compressed,
                "largest_member_uncompressed_bytes": largest_member,
                "maximum_member_compression_ratio": (
                    maximum_ratio
                    if math.isfinite(maximum_ratio)
                    else None
                ),
                "crc_test_passed": True,
            }
    except zipfile.BadZipFile as error:
        raise AcquisitionError(
            f"Invalid ZIP archive: {archive_path}"
        ) from error


def safe_remove_directory(path: Path, required_parent: Path) -> None:
    if not path.exists():
        return
    if not path.is_dir() or path.is_symlink():
        raise AcquisitionError(
            f"Refusing to remove a non-directory extraction path: {path}"
        )
    if not path_is_within(path, required_parent):
        raise AcquisitionError(
            f"Refusing to remove a path outside {required_parent}: {path}"
        )
    shutil.rmtree(path)


def extract_archive_safely(
    *,
    archive_path: Path,
    extraction_path: Path,
    overwrite: bool,
) -> dict[str, Any]:
    extraction_parent = extraction_path.parent.resolve()
    extraction_parent.mkdir(parents=True, exist_ok=True)

    if extraction_path.exists() and not overwrite:
        return {
            "action": "reused_existing_extraction",
            "extraction_path": str(extraction_path),
            "started_at_utc": None,
            "finished_at_utc": None,
        }

    if overwrite and extraction_path.exists():
        safe_remove_directory(extraction_path, extraction_parent)

    temp_path = extraction_parent / (
        f".{extraction_path.name}.extracting-{os.getpid()}"
    )
    if temp_path.exists():
        safe_remove_directory(temp_path, extraction_parent)
    temp_path.mkdir(parents=False, exist_ok=False)

    started_at = utc_now()
    try:
        with zipfile.ZipFile(archive_path, "r") as archive:
            for member in archive.infolist():
                relative = validate_zip_member_path(member.filename)
                destination = temp_path.joinpath(*relative.parts)

                if not path_is_within(destination, temp_path):
                    raise AcquisitionError(
                        f"Unsafe extraction destination: {destination}"
                    )

                if member.is_dir():
                    destination.mkdir(parents=True, exist_ok=True)
                    continue

                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member, "r") as source:
                    with destination.open("wb") as target:
                        shutil.copyfileobj(
                            source,
                            target,
                            length=8 * 1024 * 1024,
                        )

        os.replace(temp_path, extraction_path)
    except Exception:
        if temp_path.exists():
            safe_remove_directory(temp_path, extraction_parent)
        raise

    return {
        "action": "extracted",
        "extraction_path": str(extraction_path),
        "started_at_utc": started_at,
        "finished_at_utc": utc_now(),
    }


def discover_gdb_directories(extraction_path: Path) -> list[Path]:
    if not extraction_path.is_dir():
        raise AcquisitionError(
            f"Extraction directory does not exist: {extraction_path}"
        )

    candidates = sorted(
        (
            path
            for path in extraction_path.rglob("*")
            if path.is_dir() and path.name.casefold().endswith(".gdb")
        ),
        key=lambda path: str(path).casefold(),
    )
    if not candidates:
        raise AcquisitionError(
            f"No .gdb directory was found below {extraction_path}"
        )

    nested_candidates = set()
    for candidate in candidates:
        for parent in candidate.parents:
            if parent in candidates:
                nested_candidates.add(candidate)
                break
    candidates = [
        candidate
        for candidate in candidates
        if candidate not in nested_candidates
    ]
    return candidates


def inventory_gdb_with_pyogrio(
    gdb_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyogrio

    layer_rows = pyogrio.list_layers(str(gdb_path))
    records: list[dict[str, Any]] = []

    for layer_row in layer_rows:
        layer_name = str(layer_row[0])
        listed_geometry_type = canonical_text(layer_row[1])
        info = pyogrio.read_info(
            str(gdb_path),
            layer=layer_name,
        )

        fields = [
            str(field)
            for field in info.get("fields", [])
        ]
        dtypes = [
            str(dtype)
            for dtype in info.get("dtypes", [])
        ]
        feature_count_value = info.get("features")
        feature_count = (
            int(feature_count_value)
            if feature_count_value is not None
            else None
        )

        records.append(
            {
                "layer_name": layer_name,
                "geometry_type": canonical_text(
                    info.get("geometry_type")
                )
                or listed_geometry_type,
                "feature_count": feature_count,
                "crs": canonical_text(info.get("crs")),
                "encoding": canonical_text(info.get("encoding")),
                "field_count": len(fields),
                "field_names": "|".join(fields),
                "field_dtypes": "|".join(dtypes),
                "driver": canonical_text(info.get("driver"))
                or "OpenFileGDB",
            }
        )

    return records, {
        "backend": "pyogrio",
        "pyogrio_version": getattr(pyogrio, "__version__", ""),
    }


def inventory_gdb_with_fiona(
    gdb_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import fiona

    records: list[dict[str, Any]] = []
    layer_names = fiona.listlayers(str(gdb_path))

    for layer_name in layer_names:
        with fiona.open(
            str(gdb_path),
            layer=layer_name,
        ) as source:
            properties = source.schema.get("properties", {})
            fields = [str(field) for field in properties.keys()]
            dtypes = [str(dtype) for dtype in properties.values()]
            try:
                feature_count = len(source)
            except (TypeError, OSError):
                feature_count = None

            records.append(
                {
                    "layer_name": str(layer_name),
                    "geometry_type": canonical_text(
                        source.schema.get("geometry")
                    ),
                    "feature_count": feature_count,
                    "crs": canonical_text(source.crs_wkt)
                    or canonical_text(source.crs),
                    "encoding": canonical_text(
                        getattr(source, "encoding", "")
                    ),
                    "field_count": len(fields),
                    "field_names": "|".join(fields),
                    "field_dtypes": "|".join(dtypes),
                    "driver": canonical_text(source.driver),
                }
            )

    return records, {
        "backend": "fiona",
        "fiona_version": getattr(fiona, "__version__", ""),
    }


def inventory_gdb(
    gdb_path: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pyogrio_error: Exception | None = None
    try:
        return inventory_gdb_with_pyogrio(gdb_path)
    except ImportError as error:
        pyogrio_error = error
    except Exception as error:
        pyogrio_error = error

    try:
        records, backend = inventory_gdb_with_fiona(gdb_path)
        backend["pyogrio_failure"] = (
            f"{type(pyogrio_error).__name__}: {pyogrio_error}"
            if pyogrio_error is not None
            else None
        )
        return records, backend
    except ImportError as fiona_error:
        raise AcquisitionError(
            "Neither Pyogrio nor Fiona is available for FGDB layer inventory."
        ) from fiona_error
    except Exception as fiona_error:
        raise AcquisitionError(
            "Both FGDB inventory backends failed. "
            f"Pyogrio: {type(pyogrio_error).__name__}: {pyogrio_error}; "
            f"Fiona: {type(fiona_error).__name__}: {fiona_error}"
        ) from fiona_error


def directory_size_bytes(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        if child.is_file() and not child.is_symlink():
            total += child.stat().st_size
    return total


def build_package_result(
    *,
    package: Mapping[str, Any],
    args: argparse.Namespace,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    archive_path = Path(package["archive_path"])
    extraction_path = Path(package["extraction_path"])
    url = str(package["download_url"])
    work_unit_code = str(package["work_unit_code"])

    head = retrieve_head_metadata(
        url,
        timeout_seconds=args.timeout_seconds,
        user_agent=args.user_agent,
        skip=args.skip_head,
    )
    expected_length = (
        head.get("content_length_bytes")
        if head.get("succeeded")
        else None
    )

    download = download_archive(
        url=url,
        destination=archive_path,
        timeout_seconds=args.timeout_seconds,
        chunk_size_bytes=args.chunk_size_bytes,
        user_agent=args.user_agent,
        expected_content_length=expected_length,
        no_resume=args.no_resume,
        overwrite=args.overwrite_download,
    )

    zip_validation = validate_zip_archive(
        archive_path,
        max_members=args.max_zip_members,
        max_uncompressed_bytes=args.max_uncompressed_bytes,
        max_member_compression_ratio=(
            args.max_member_compression_ratio
        ),
    )

    extraction = extract_archive_safely(
        archive_path=archive_path,
        extraction_path=extraction_path,
        overwrite=args.overwrite_extraction,
    )
    gdb_paths = discover_gdb_directories(extraction_path)

    inventory_records: list[dict[str, Any]] = []
    gdb_audits: list[dict[str, Any]] = []

    for gdb_index, gdb_path in enumerate(gdb_paths, start=1):
        layers, backend = inventory_gdb(gdb_path)
        if not layers:
            raise AcquisitionError(
                f"FGDB contains no discoverable layers: {gdb_path}"
            )

        for layer in layers:
            inventory_records.append(
                {
                    "work_unit_code": work_unit_code,
                    "package_filename": package["package_filename"],
                    "archive_sha256": download["archive_sha256"],
                    "gdb_index": gdb_index,
                    "gdb_path": str(gdb_path),
                    **layer,
                }
            )

        gdb_audits.append(
            {
                "gdb_index": gdb_index,
                "path": str(gdb_path),
                "relative_to_extraction": str(
                    gdb_path.relative_to(extraction_path)
                ),
                "size_bytes": directory_size_bytes(gdb_path),
                "layer_count": len(layers),
                "inventory_backend": backend,
            }
        )

    package_result = {
        "work_unit_code": work_unit_code,
        "package_filename": package["package_filename"],
        "download_url": url,
        "resolution_status": package["resolution_status"],
        "archive_path": str(archive_path),
        "extraction_path": str(extraction_path),
        "official_url_validation": package[
            "official_url_validation"
        ],
        "head_request": head,
        "download": download,
        "zip_validation": zip_validation,
        "extraction": extraction,
        "gdb_count": len(gdb_paths),
        "gdbs": gdb_audits,
        "layer_count": len(inventory_records),
    }
    return package_result, inventory_records


def output_metadata(
    path: Path,
    *,
    row_count: int | None = None,
) -> dict[str, Any]:
    record = {
        "path": str(path),
        "exists": path.exists(),
        "size_bytes": path.stat().st_size if path.exists() else 0,
        "sha256": sha256_file(path) if path.exists() else "",
    }
    if row_count is not None:
        record["row_count"] = row_count
    return record


def markdown_table(
    frame: pd.DataFrame,
    columns: Iterable[str],
) -> str:
    columns = list(columns)
    if frame.empty:
        return "_No rows._"

    subset = frame.loc[:, columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in subset.itertuples(index=False, name=None):
        values: list[str] = []
        for value in row:
            if isinstance(value, float):
                values.append(
                    ""
                    if not math.isfinite(value)
                    else f"{value:.8g}"
                )
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def write_report(
    *,
    audit: Mapping[str, Any],
    inventory: pd.DataFrame,
    path: Path,
) -> None:
    package_rows = pd.DataFrame(
        [
            {
                "work_unit_code": package["work_unit_code"],
                "package_filename": package["package_filename"],
                "archive_size_bytes": package["download"][
                    "archive_size_bytes"
                ],
                "archive_sha256": package["download"][
                    "archive_sha256"
                ],
                "gdb_count": package["gdb_count"],
                "layer_count": package["layer_count"],
                "download_action": package["download"]["action"],
                "extraction_action": package["extraction"]["action"],
            }
            for package in audit["packages"]
        ]
    )
    package_table = markdown_table(
        package_rows,
        [
            "work_unit_code",
            "package_filename",
            "archive_size_bytes",
            "archive_sha256",
            "gdb_count",
            "layer_count",
            "download_action",
            "extraction_action",
        ],
    )

    geometry_summary = (
        inventory.groupby("geometry_type", dropna=False)
        .agg(
            layer_count=("layer_name", "size"),
            total_feature_count=("feature_count", "sum"),
        )
        .reset_index()
        .sort_values("geometry_type", kind="stable")
    )
    geometry_table = markdown_table(
        geometry_summary,
        [
            "geometry_type",
            "layer_count",
            "total_feature_count",
        ],
    )

    report = f"""# NHN FGDB acquisition

## Status

```text
acquisition: {audit['status']}
package count: {audit['summary']['package_count']}
FGDB count: {audit['summary']['gdb_count']}
layer count: {audit['summary']['layer_count']}
```

## Packages

{package_table}

## Layer geometry summary

{geometry_table}

## Contract

Every package was required to have:

- `download_ready=true`;
- an accepted exact-resolution status;
- an HTTPS URL below the official NRCan English NHN FGDB directory;
- a ZIP filename matching the official URL;
- a destination below `raw/downloaded_work_units`.

Every archive passed path-safety, symbolic-link, size, compression-ratio, CRC,
and File Geodatabase presence checks before extraction.

## Outputs

- Layer inventory: `{audit['outputs']['layer_inventory']['path']}`
- Acquisition audit: `{audit['outputs']['audit_json']['path']}`
- Acquisition report: `{audit['outputs']['report_md']['path']}`

## Next stage

Inspect the layer inventory, identify the polygonal surface-water layers, then
prepare and clip them to the Montréal hydrology domain. This acquisition stage
does not decide which NHN layers represent the water mask.
"""
    path.write_text(report, encoding="utf-8")


def main() -> int:
    started_at = datetime.now(timezone.utc)
    started_monotonic = time.monotonic()
    args = parse_arguments()

    if args.timeout_seconds <= 0:
        raise AcquisitionError("--timeout-seconds must be positive.")
    if args.chunk_size_bytes <= 0:
        raise AcquisitionError("--chunk-size-bytes must be positive.")
    if args.max_zip_members <= 0:
        raise AcquisitionError("--max-zip-members must be positive.")
    if args.max_uncompressed_bytes <= 0:
        raise AcquisitionError(
            "--max-uncompressed-bytes must be positive."
        )
    if (
        args.max_member_compression_ratio <= 0
        or not math.isfinite(args.max_member_compression_ratio)
    ):
        raise AcquisitionError(
            "--max-member-compression-ratio must be finite and positive."
        )

    outputs = prepare_outputs(
        args.output_dir,
        args.overwrite_outputs,
    )
    manifest_frame, packages = load_manifest(
        args.manifest,
        DATASET_ROOT,
    )

    package_results: list[dict[str, Any]] = []
    inventory_records: list[dict[str, Any]] = []

    for package_number, package in enumerate(packages, start=1):
        print(
            f"[{package_number}/{len(packages)}] "
            f"Acquiring {package['package_filename']}..."
        )
        package_result, package_inventory = build_package_result(
            package=package,
            args=args,
        )
        package_results.append(package_result)
        inventory_records.extend(package_inventory)

    inventory = pd.DataFrame.from_records(inventory_records)
    if inventory.empty:
        raise AcquisitionError(
            "Acquisition produced no FGDB layer inventory rows."
        )

    inventory = inventory.sort_values(
        [
            "work_unit_code",
            "gdb_index",
            "layer_name",
        ],
        kind="stable",
    ).reset_index(drop=True)
    inventory.to_csv(outputs["inventory"], index=False)

    summary = {
        "package_count": len(package_results),
        "gdb_count": sum(
            package["gdb_count"]
            for package in package_results
        ),
        "layer_count": len(inventory),
        "total_archive_bytes": sum(
            int(package["download"]["archive_size_bytes"])
            for package in package_results
        ),
        "total_feature_count_where_available": int(
            pd.to_numeric(
                inventory["feature_count"],
                errors="coerce",
            ).fillna(0).sum()
        ),
        "geometry_type_counts": {
            str(key): int(value)
            for key, value in inventory[
                "geometry_type"
            ].fillna("").value_counts().sort_index().items()
        },
    }

    finished_at = datetime.now(timezone.utc)
    audit: dict[str, Any] = {
        "status": "PASS",
        "script": {
            "name": SCRIPT_NAME,
            "version": SCRIPT_VERSION,
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
            "python": sys.version,
            "platform": platform.platform(),
            "started_at_utc": started_at.isoformat(),
            "finished_at_utc": finished_at.isoformat(),
            "elapsed_seconds": (
                time.monotonic() - started_monotonic
            ),
        },
        "inputs": {
            "manifest": {
                "path": str(args.manifest),
                "sha256": sha256_file(args.manifest),
                "row_count": len(manifest_frame),
                "columns": list(manifest_frame.columns),
            },
        },
        "parameters": {
            "timeout_seconds": args.timeout_seconds,
            "chunk_size_bytes": args.chunk_size_bytes,
            "max_zip_members": args.max_zip_members,
            "max_uncompressed_bytes": (
                args.max_uncompressed_bytes
            ),
            "max_member_compression_ratio": (
                args.max_member_compression_ratio
            ),
            "no_resume": args.no_resume,
            "skip_head": args.skip_head,
            "overwrite_download": args.overwrite_download,
            "overwrite_extraction": args.overwrite_extraction,
            "official_host": OFFICIAL_HOST,
            "official_path_prefix": OFFICIAL_PATH_PREFIX,
            "accepted_resolution_statuses": sorted(
                ACCEPTED_RESOLUTION_STATUSES
            ),
        },
        "packages": package_results,
        "summary": summary,
        "validation": {
            "all_manifest_rows_download_ready": True,
            "all_resolution_statuses_accepted": True,
            "all_urls_official_https": True,
            "all_destinations_below_download_root": True,
            "all_archives_zip_valid": all(
                package["zip_validation"]["zip_valid"]
                for package in package_results
            ),
            "all_archives_crc_valid": all(
                package["zip_validation"]["crc_test_passed"]
                for package in package_results
            ),
            "all_packages_contain_gdb": all(
                package["gdb_count"] > 0
                for package in package_results
            ),
            "all_gdbs_have_layers": all(
                gdb["layer_count"] > 0
                for package in package_results
                for gdb in package["gdbs"]
            ),
        },
        "next_step": (
            "Inspect nhn_fgdb_layer_inventory.csv, then generate the NHN "
            "surface-water polygon preparation stage."
        ),
        "outputs": {
            "layer_inventory": output_metadata(
                outputs["inventory"],
                row_count=len(inventory),
            ),
            "audit_json": {
                "path": str(outputs["audit"]),
            },
            "report_md": {
                "path": str(outputs["report"]),
            },
        },
    }

    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    write_report(
        audit=audit,
        inventory=inventory,
        path=outputs["report"],
    )

    audit["outputs"]["audit_json"].update(
        output_metadata(outputs["audit"])
    )
    audit["outputs"]["report_md"].update(
        output_metadata(outputs["report"])
    )
    with outputs["audit"].open("w", encoding="utf-8") as handle:
        json.dump(
            json_safe(audit),
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )

    print()
    print("===== NHN FGDB ACQUISITION =====")
    print("status: PASS")
    print(f"packages: {summary['package_count']:,}")
    print(f"FGDB directories: {summary['gdb_count']:,}")
    print(f"layers: {summary['layer_count']:,}")
    print(f"inventory: {outputs['inventory']}")
    print(f"audit: {outputs['audit']}")
    print(f"report: {outputs['report']}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (
        AcquisitionError,
        FileNotFoundError,
        FileExistsError,
        urllib.error.URLError,
        OSError,
        ValueError,
        zipfile.BadZipFile,
    ) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        raise SystemExit(1) from error
