"""Safe export helpers for analysis results and download filenames.

Pure functions only: no Streamlit, no HTTP, no backend imports. The CSV is
built from rows the backend already returned and verified; nothing here
re-runs an analysis, recomputes a value, or changes a cell. Values are written
exactly as the backend sent them, with a missing value represented by an empty
field.
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

from frontend.charts import result_columns

if TYPE_CHECKING:  # pragma: no cover - typing only
    from frontend.api_client import AskAnalysis

#: Longest filename this module produces, before the extension.
MAX_FILENAME_STEM = 120
DEFAULT_RESULT_FILENAME = "analysis-result.csv"


def sanitize_filename(value: object, *, fallback: str) -> str:
    """Reduce a caller- or file-derived name to a safe single path segment.

    Path separators, control characters, and characters with meaning in a URL
    or filesystem are replaced. The result never contains a directory part.
    """

    if not isinstance(value, str):
        return fallback
    # Keep only the final path segment, whichever separator was used.
    candidate = value.replace("\\", "/").rsplit("/", 1)[-1]
    kept = [
        character
        if (character.isalnum() or character in "._-")
        else "_"
        for character in candidate
    ]
    cleaned = "".join(kept).strip("._-")
    if not cleaned:
        return fallback
    if len(cleaned) > MAX_FILENAME_STEM:
        cleaned = cleaned[:MAX_FILENAME_STEM].rstrip("._-") or fallback
    return cleaned


def _stem(filename: str | None, fallback: str) -> str:
    if isinstance(filename, str) and filename.strip():
        base = sanitize_filename(filename, fallback=fallback)
        stem, dot, _extension = base.rpartition(".")
        if dot and stem:
            return stem
        return base
    return fallback


def result_csv_filename(dataset_filename: str | None) -> str:
    """A meaningful, sanitized filename for one analysis result download."""

    if not isinstance(dataset_filename, str) or not dataset_filename.strip():
        return DEFAULT_RESULT_FILENAME
    stem = _stem(dataset_filename, "analysis")
    suffix = "-analysis.csv"
    return f"{stem[: MAX_FILENAME_STEM - len(suffix)]}{suffix}"


def dataset_download_filename(
    dataset_filename: str | None,
    file_format: str,
) -> str:
    """Fallback download name for a dataset snapshot in ``file_format``."""

    extension = "xlsx" if file_format == "xlsx" else "csv"
    stem = _stem(dataset_filename, "dataset")
    suffix = f".{extension}"
    return f"{stem[: MAX_FILENAME_STEM - len(suffix)]}{suffix}"


def _cell(value: Any) -> str:
    """One CSV cell, preserving the backend's value as text."""

    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def rows_csv_bytes(
    columns: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> bytes:
    """Serialise the given rows to UTF-8 CSV with a header row.

    Column order is the caller's; each row is read by column name so a row
    object with a different key order is still written under the right header.
    An empty row list returns ``b""`` (there is no header to invent).
    """

    if not rows:
        return b""
    ordered = [str(column) for column in columns]
    if not ordered:
        ordered = list(result_columns(rows))
    if not ordered:
        return b""
    buffer = io.StringIO(newline="")
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(ordered)
    for row in rows:
        writer.writerow([_cell(row.get(column)) for column in ordered])
    return buffer.getvalue().encode("utf-8")


def analysis_csv_bytes(analysis: "AskAnalysis") -> bytes:
    """CSV bytes for the verified rows an analysis returned, or ``b""``."""

    if not analysis.rows:
        return b""
    return rows_csv_bytes(result_columns(analysis.rows), analysis.rows)


__all__ = [
    "DEFAULT_RESULT_FILENAME",
    "analysis_csv_bytes",
    "dataset_download_filename",
    "result_csv_filename",
    "rows_csv_bytes",
    "sanitize_filename",
]
