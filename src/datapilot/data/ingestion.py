"""Read supported tabular uploads into Pandas without executing workbook formulas."""

from pathlib import Path
from typing import Any
from datetime import date, datetime, timedelta
from decimal import Decimal
import math
import xml.etree.ElementTree as ElementTree
import zlib

import pandas as pd
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException

from datapilot.core.errors import InvalidDatasetError
from datapilot.data.validation import (
    DEFAULT_DATASET_LIMITS,
    DatasetLimits,
    validate_csv_structure,
    validate_extension,
    validate_xlsx_container,
)


def _unique_column_names(names: list[str]) -> list[str]:
    """Make duplicate and blank headers unique in a stable, collision-safe way."""

    used: set[str] = set()
    result: list[str] = []
    for index, name in enumerate(names):
        base = name or f"Unnamed: {index}"
        candidate = base
        suffix = 1
        while candidate in used:
            candidate = f"{base}.{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


def read_dataset(
    path: Path,
    extension: str | None = None,
    limits: DatasetLimits = DEFAULT_DATASET_LIMITS,
) -> pd.DataFrame:
    """Validate and parse a CSV or XLSX file into one DataFrame."""

    detected_extension = validate_extension(f"upload{extension or path.suffix}")
    try:
        if path.stat().st_size == 0:
            raise InvalidDatasetError("The uploaded dataset is empty.")
    except OSError as exc:
        raise InvalidDatasetError("The uploaded dataset could not be read.") from exc

    if detected_extension == ".csv":
        headers = validate_csv_structure(path, limits)
        columns = _unique_column_names(headers)
        try:
            frame = pd.read_csv(
                path,
                encoding="utf-8-sig",
                header=0,
                names=columns,
                on_bad_lines="error",
                low_memory=False,
            )
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
            raise InvalidDatasetError("The CSV file is malformed or unreadable.") from exc
    else:
        validate_xlsx_container(path, limits)
        frame = _read_xlsx(path, limits)

    if frame.empty or frame.shape[1] == 0:
        raise InvalidDatasetError("The uploaded dataset must contain data rows and columns.")
    return frame


def _read_xlsx(path: Path, limits: DatasetLimits) -> pd.DataFrame:
    try:
        with path.open("rb") as source:
            workbook = load_workbook(
                source,
                read_only=True,
                data_only=True,
                keep_links=False,
            )
            try:
                if not workbook.worksheets:
                    raise InvalidDatasetError("The workbook does not contain a worksheet.")
                worksheet = workbook.worksheets[0]
                if (
                    worksheet.max_column is not None
                    and worksheet.max_column > limits.max_columns
                ):
                    raise InvalidDatasetError(
                        "The dataset exceeds the maximum column count."
                    )
                if (
                    worksheet.max_row is not None
                    and worksheet.max_row > limits.max_rows + 1
                ):
                    raise InvalidDatasetError(
                        "The dataset exceeds the maximum row count."
                    )
                rows = worksheet.iter_rows(values_only=True)
                header = next(rows, None)
                if header is None:
                    raise InvalidDatasetError("The uploaded dataset is empty.")
                header_width = max(
                    (index + 1 for index, value in enumerate(header) if value is not None),
                    default=0,
                )
                if header_width == 0:
                    raise InvalidDatasetError("The uploaded dataset has no column names.")
                if header_width > limits.max_columns:
                    raise InvalidDatasetError(
                        "The dataset exceeds the maximum column count."
                    )
                header_values = [
                    "" if value is None else str(value)
                    for value in header[:header_width]
                ]
                if len(header_values) > limits.max_cells:
                    raise InvalidDatasetError(
                        "The dataset exceeds the maximum cell count."
                    )
                for value in header_values:
                    if len(value) > limits.max_cell_text_length:
                        raise InvalidDatasetError(
                            "A dataset cell exceeds the maximum text length."
                        )
                columns = _unique_column_names(header_values)
                width = len(columns)
                total_cells = width
                row_count = 0
                batch: list[tuple[Any, ...]] = []
                batches: list[pd.DataFrame] = []
                for row in rows:
                    if any(value is not None for value in row[width:]):
                        raise InvalidDatasetError(
                            "The workbook contains data beyond the header width."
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
                    selected = row[:width]
                    for value in selected:
                        if isinstance(value, str) and len(value) > limits.max_cell_text_length:
                            raise InvalidDatasetError(
                                "A dataset cell exceeds the maximum text length."
                            )
                    batch.append(selected)
                    if len(batch) == 512:
                        batches.append(pd.DataFrame.from_records(batch, columns=columns))
                        batch = []
                if batch:
                    batches.append(pd.DataFrame.from_records(batch, columns=columns))
                if row_count == 0:
                    raise InvalidDatasetError(
                        "The uploaded dataset contains no data rows."
                    )
                frame = pd.concat(batches, ignore_index=True)
            finally:
                workbook.close()
    except InvalidDatasetError:
        raise
    except (
        InvalidFileException,
        OSError,
        ValueError,
        KeyError,
        ElementTree.ParseError,
        EOFError,
        NotImplementedError,  # unsupported ZIP compression method
        zlib.error,
    ) as exc:
        raise InvalidDatasetError("The .xlsx file is malformed or unreadable.") from exc
    return frame


def json_safe_value(value: Any) -> Any:
    """Convert Pandas and NumPy scalar values into JSON-safe Python values.

    Anything that is not a JSON scalar is stringified rather than returned
    as-is, so an unexpected cell type can never escape through an API response.
    Non-finite floats become ``None`` so a NaN or infinity is reported as
    missing instead of producing invalid JSON.
    """

    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, (datetime, date)):
        # openpyxl returns native date/datetime objects for date cells.
        return value.isoformat()
    if isinstance(value, timedelta):
        return value.total_seconds()
    if isinstance(value, Decimal):
        value = float(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if hasattr(value, "item"):
        try:
            value = value.item()
        except (AttributeError, ValueError):
            return str(value)
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, int, bool)):
        return value
    return str(value)
