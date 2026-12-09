"""Validation and resource limits for uploaded tabular files."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
import zipfile
import zlib

from datapilot.core.errors import (
    InvalidDatasetError,
    UnsupportedDatasetError,
)
from datapilot.core.settings import Settings

SUPPORTED_EXTENSIONS = {".csv", ".xlsx"}
_MAX_CONTENT_TYPES_BYTES = 1024 * 1024


@dataclass(frozen=True)
class DatasetLimits:
    """Bounds applied before and during dataset parsing."""

    max_rows: int = 100_000
    max_columns: int = 200
    max_cells: int = 2_000_000
    max_cell_text_length: int = 10_000
    max_xlsx_zip_members: int = 1_000
    max_xlsx_uncompressed_size_bytes: int = 100 * 1024 * 1024
    max_xlsx_compression_ratio: float = 100.0

    @classmethod
    def from_settings(cls, settings: Settings) -> DatasetLimits:
        return cls(
            max_rows=settings.max_dataset_rows,
            max_columns=settings.max_dataset_columns,
            max_cells=settings.max_dataset_cells,
            max_cell_text_length=settings.max_cell_text_length,
            max_xlsx_zip_members=settings.max_xlsx_zip_members,
            max_xlsx_uncompressed_size_bytes=(
                settings.max_xlsx_uncompressed_size_bytes
            ),
            max_xlsx_compression_ratio=settings.max_xlsx_compression_ratio,
        )


DEFAULT_DATASET_LIMITS = DatasetLimits()


def validate_extension(filename: str) -> str:
    """Return a supported lowercase extension without treating the name as a path."""

    extension = Path(filename.replace("\\", "/")).suffix.lower()
    if extension == ".xls":
        raise UnsupportedDatasetError("Excel .xls files are not supported.")
    if extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedDatasetError("Only .csv and .xlsx files are supported.")
    return extension


def _validate_column_count(count: int, limits: DatasetLimits) -> None:
    if count > limits.max_columns:
        raise InvalidDatasetError("The dataset exceeds the maximum column count.")
    if count > limits.max_cells:
        raise InvalidDatasetError("The dataset exceeds the maximum cell count.")


def _validate_cell_text(value: str, limits: DatasetLimits) -> None:
    if len(value) > limits.max_cell_text_length:
        raise InvalidDatasetError("A dataset cell exceeds the maximum text length.")


def validate_csv_structure(
    path: Path,
    limits: DatasetLimits = DEFAULT_DATASET_LIMITS,
) -> list[str]:
    """Check CSV encoding, shape, and cell lengths before Pandas parses it."""

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as source:
            reader = csv.reader(source, strict=True)
            header = next((row for row in reader if row), None)
            if header is None:
                raise InvalidDatasetError("The uploaded dataset is empty.")
            _validate_column_count(len(header), limits)
            for value in header:
                _validate_cell_text(value, limits)

            width = len(header)
            row_count = 0
            total_cells = width
            for row in reader:
                if not row:
                    continue
                if len(row) != width:
                    raise InvalidDatasetError(
                        "The CSV file has inconsistent row lengths."
                    )
                row_count += 1
                if row_count > limits.max_rows:
                    raise InvalidDatasetError(
                        "The dataset exceeds the maximum row count."
                    )
                total_cells += width
                if total_cells > limits.max_cells:
                    raise InvalidDatasetError(
                        "The dataset exceeds the maximum cell count."
                    )
                for value in row:
                    _validate_cell_text(value, limits)
            if row_count == 0:
                raise InvalidDatasetError(
                    "The uploaded dataset contains no data rows."
                )
            return header
    except UnicodeDecodeError as exc:
        raise InvalidDatasetError("The CSV file must use UTF-8 encoding.") from exc
    except csv.Error as exc:
        raise InvalidDatasetError("The CSV file is malformed.") from exc


def validate_xlsx_container(
    path: Path,
    limits: DatasetLimits = DEFAULT_DATASET_LIMITS,
) -> None:
    """Inspect an .xlsx ZIP directory and bound decompression before parsing."""

    try:
        with zipfile.ZipFile(path) as workbook:
            members = workbook.infolist()
            if len(members) > limits.max_xlsx_zip_members:
                raise InvalidDatasetError(
                    "The workbook exceeds the maximum ZIP member count."
                )

            seen_names: set[str] = set()
            total_uncompressed_size = 0
            for member in members:
                name = member.filename.casefold()
                if name in seen_names:
                    raise InvalidDatasetError(
                        "The workbook contains duplicate ZIP members."
                    )
                seen_names.add(name)
                if member.flag_bits & 0x1:
                    raise InvalidDatasetError(
                        "Encrypted workbooks are not supported."
                    )
                if (
                    name.startswith("/")
                    or "\\" in name
                    or any(part == ".." for part in name.split("/"))
                ):
                    raise InvalidDatasetError(
                        "The workbook contains an invalid ZIP member path."
                    )
                total_uncompressed_size += member.file_size
                if total_uncompressed_size > limits.max_xlsx_uncompressed_size_bytes:
                    raise InvalidDatasetError(
                        "The workbook exceeds the maximum uncompressed size."
                    )
                if member.file_size and (
                    member.compress_size == 0
                    or member.file_size / member.compress_size
                    > limits.max_xlsx_compression_ratio
                ):
                    raise InvalidDatasetError(
                        "The workbook exceeds the maximum compression ratio."
                    )

            if (
                "[content_types].xml" not in seen_names
                or "xl/workbook.xml" not in seen_names
            ):
                raise InvalidDatasetError(
                    "The uploaded file is not a valid .xlsx workbook."
                )
            if any(
                "vbaproject.bin" in name or "xl/macrosheets/" in name
                for name in seen_names
            ):
                raise UnsupportedDatasetError(
                    "Macro-enabled workbooks are not supported."
                )

            content_types = next(
                member
                for member in members
                if member.filename.casefold() == "[content_types].xml"
            )
            with workbook.open(content_types) as source:
                content_type_data = source.read(_MAX_CONTENT_TYPES_BYTES + 1)
            if len(content_type_data) > _MAX_CONTENT_TYPES_BYTES:
                raise InvalidDatasetError(
                    "The workbook content types are malformed."
                )
            if b"macroenabled" in content_type_data.lower():
                raise UnsupportedDatasetError(
                    "Macro-enabled workbooks are not supported."
                )
            if workbook.testzip() is not None:
                raise InvalidDatasetError(
                    "The uploaded file is not a valid .xlsx workbook."
                )
    except (
        zipfile.BadZipFile,
        zipfile.LargeZipFile,
        OSError,
        RuntimeError,
        NotImplementedError,  # unsupported ZIP compression method
        zlib.error,
    ) as exc:
        raise InvalidDatasetError(
            "The uploaded file is not a valid .xlsx workbook."
        ) from exc
