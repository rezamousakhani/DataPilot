"""HTTP access to the DataPilot backend.

The client is deliberately small: it owns transport, timeouts, status handling,
and response-shape checks for the endpoints the frontend uses. It contains no
product logic — no planning, no analysis, no dataset handling — so the backend
remains the only place those rules live.

One client instance belongs to one request or one Streamlit session. Nothing is
cached globally, because a process-wide client would be shared by every user.
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import quote, unquote, urlsplit

import httpx

from frontend.errors import ErrorKind, FrontendError, safe_error_code
from frontend.export import sanitize_filename

DEFAULT_BASE_URL = "http://127.0.0.1:8000"
BASE_URL_ENV = "DATAPILOT_API_BASE_URL"

CONNECT_TIMEOUT_SECONDS = 5.0
WRITE_TIMEOUT_SECONDS = 10.0
POOL_TIMEOUT_SECONDS = 5.0
#: HTTPX read/inactivity timeout. Connect, write, and pool timeouts are set
#: separately below. This value is chosen with headroom above the expected
#: backend planning plus analysis latency, but it is not an end-to-end
#: wall-clock deadline: a request that keeps making progress can take longer
#: than 60 seconds overall.
READ_TIMEOUT_SECONDS = 60.0

_ALLOWED_SCHEMES = frozenset({"http", "https"})


@dataclass(frozen=True, slots=True)
class HealthStatus:
    """The backend's self-reported health."""

    status: str
    service: str


@dataclass(frozen=True, slots=True)
class DatasetColumn:
    """One column as the backend reports it after upload."""

    name: str
    data_type: str


@dataclass(frozen=True, slots=True)
class DatasetMetadata:
    """The upload response, projected onto the fields the UI displays.

    Timestamps stay as the ISO strings the backend returns; formatting them is
    a presentation concern, and parsing here would add a failure mode the
    contract does not require.
    """

    dataset_id: str
    filename: str
    file_type: str
    row_count: int
    column_count: int
    columns: tuple[DatasetColumn, ...]
    created_at: str
    expires_at: str

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetMetadata":
        """Validate an upload response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="dataset payload is not an object"
            )
        columns_payload = payload.get("columns")
        if not isinstance(columns_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="dataset columns are missing"
            )
        columns: list[DatasetColumn] = []
        for entry in columns_payload:
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="dataset column is malformed"
                )
            columns.append(
                DatasetColumn(
                    name=_required_text(entry, "name"),
                    data_type=_required_text(entry, "data_type"),
                )
            )
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            filename=_required_text(payload, "filename"),
            file_type=_required_text(payload, "file_type"),
            row_count=_required_count(payload, "row_count"),
            column_count=_required_count(payload, "column_count"),
            columns=tuple(columns),
            created_at=_required_text(payload, "created_at"),
            expires_at=_required_text(payload, "expires_at"),
        )


def _required_text(payload: dict[str, Any], key: str) -> str:
    value = payload.get(key)
    if not isinstance(value, str) or not value:
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"dataset field {key} is missing"
        )
    return value


def _required_count(payload: dict[str, Any], key: str) -> int:
    value = payload.get(key)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"dataset field {key} is invalid"
        )
    return value


#: ``GET /datasets/{id}/preview`` declares ``limit: Query(ge=1, le=100) = 20``.
#: The frontend mirrors those bounds so it never sends a request the backend
#: would reject for its own limit, and never assumes a larger page exists.
PREVIEW_MIN_LIMIT = 1
PREVIEW_MAX_LIMIT = 100
PREVIEW_DEFAULT_LIMIT = 20

#: The only ``kind`` values ``ColumnSchema`` can report. Anything else means the
#: frontend and backend disagree about the schema contract.
SCHEMA_KINDS = frozenset({"numeric", "datetime", "boolean", "string"})

#: ``AskRequest`` declares ``question: str = Field(max_length=5000)``. The
#: configured limit enforced by the planning service may be smaller; that is the
#: backend's decision, so the frontend only mirrors the hard API bound.
ASK_QUESTION_MAX_CHARS = 5000

#: The only reason codes ``AskUnsupported`` can carry.
UNSUPPORTED_REASONS = frozenset(
    {
        "unsupported_operation",
        "ambiguous_question",
        "insufficient_dataset_context",
        "unsupported_data_type",
    }
)

#: The date granularities ``DateGrouping`` accepts, and the aggregate
#: functions ``Aggregation`` accepts. Both are closed enums in the backend
#: contract, so an unknown value means the two sides disagree.
DATE_GRANULARITIES = frozenset({"day", "week", "month", "quarter", "year"})
AGGREGATION_FUNCTIONS = frozenset(
    {"count", "count_distinct", "sum", "average", "median", "min", "max"}
)
SORT_DIRECTIONS = frozenset({"asc", "desc"})


@dataclass(frozen=True, slots=True)
class DatasetPreview:
    """A bounded page of rows, exactly as the backend returned them.

    The view renders these values verbatim. Nothing here summarises, converts,
    or recomputes a cell: the backend already applied ``json_safe_value``.
    """

    dataset_id: str
    columns: tuple[str, ...]
    rows: tuple[dict[str, Any], ...]
    returned_rows: int

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetPreview":
        """Validate a preview response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="preview payload is not an object"
            )
        columns_payload = payload.get("columns")
        if not isinstance(columns_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="preview columns are missing"
            )
        columns = tuple(_preview_column(name) for name in columns_payload)
        rows_payload = payload.get("rows")
        if not isinstance(rows_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="preview rows are missing"
            )
        rows = tuple(_preview_row(entry, columns) for entry in rows_payload)
        returned = _required_count(payload, "returned_rows")
        if returned != len(rows):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preview row count does not match the rows sent",
            )
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            columns=columns,
            rows=rows,
            returned_rows=returned,
        )


def _preview_column(value: object) -> str:
    if not isinstance(value, str) or not value:
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail="preview column name is invalid"
        )
    return value


def _preview_row(entry: object, columns: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(entry, dict):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail="preview row is not an object"
        )
    for key in entry:
        if key not in columns:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preview row has a column that was not declared",
            )
    return dict(entry)


@dataclass(frozen=True, slots=True)
class DatasetColumnSchema:
    """One column's coarse analysis kind, as ``/schema`` reports it."""

    name: str
    kind: str


@dataclass(frozen=True, slots=True)
class DatasetSchema:
    """The column allowlist the backend uses to validate analysis plans."""

    dataset_id: str
    row_count: int
    columns: tuple[DatasetColumnSchema, ...]

    @property
    def kinds(self) -> dict[str, str]:
        """Column name to backend kind, for chart-eligibility checks."""

        return {column.name: column.kind for column in self.columns}

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetSchema":
        """Validate a schema response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="schema payload is not an object"
            )
        columns_payload = payload.get("columns")
        if not isinstance(columns_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="schema columns are missing"
            )
        columns: list[DatasetColumnSchema] = []
        for entry in columns_payload:
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="schema column is malformed"
                )
            kind = _required_text(entry, "kind")
            if kind not in SCHEMA_KINDS:
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="schema column kind is not one the frontend knows",
                )
            columns.append(
                DatasetColumnSchema(name=_required_text(entry, "name"), kind=kind)
            )
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            row_count=_required_count(payload, "row_count"),
            columns=tuple(columns),
        )


# ---------------------------------------------------------------------------
# Shared response helpers
# ---------------------------------------------------------------------------


def _required_number(payload: dict[str, Any], key: str) -> float:
    value = payload.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not a number"
        )
    return float(value)


def _optional_number(payload: dict[str, Any], key: str) -> float | None:
    value = payload.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not a number"
        )
    return float(value)


def _required_bool(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key)
    if not isinstance(value, bool):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not a boolean"
        )
    return value


def _optional_text(payload: dict[str, Any], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not text"
        )
    return value


def _required_object(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    if not isinstance(value, dict):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not an object"
        )
    return value


def _optional_object(payload: dict[str, Any], key: str) -> dict[str, Any] | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not an object"
        )
    return value


def _text_tuple(value: object, key: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not a list"
        )
    names: list[str] = []
    for entry in value:
        if not isinstance(entry, str) or not entry:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail=f"field {key} has a non-string"
            )
        names.append(entry)
    return tuple(names)


def _required_entries(payload: dict[str, Any], key: str) -> list[Any]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"field {key} is not a list"
        )
    return value


def _row_count_matches(declared: int, rows: tuple[Any, ...], key: str) -> None:
    if declared != len(rows):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE,
            detail=f"field {key} does not match the rows sent",
        )


# ---------------------------------------------------------------------------
# Data quality
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class MissingSummary:
    """Missing cells across the whole dataset."""

    total_cells: int
    missing_cells: int
    missing_percentage: float
    columns_with_missing: int
    complete_columns: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "MissingSummary":
        return cls(
            total_cells=_required_count(payload, "total_cells"),
            missing_cells=_required_count(payload, "missing_cells"),
            missing_percentage=_required_number(payload, "missing_percentage"),
            columns_with_missing=_required_count(payload, "columns_with_missing"),
            complete_columns=_required_count(payload, "complete_columns"),
        )


@dataclass(frozen=True, slots=True)
class DuplicateSummary:
    """Rows that repeat an earlier row across every column."""

    duplicate_rows: int
    duplicate_percentage: float

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "DuplicateSummary":
        return cls(
            duplicate_rows=_required_count(payload, "duplicate_rows"),
            duplicate_percentage=_required_number(payload, "duplicate_percentage"),
        )


@dataclass(frozen=True, slots=True)
class NumericStatistics:
    """Descriptive statistics for one numeric column, when profiling has them."""

    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None
    standard_deviation: float | None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "NumericStatistics":
        return cls(
            minimum=_optional_number(payload, "min"),
            maximum=_optional_number(payload, "max"),
            mean=_optional_number(payload, "mean"),
            median=_optional_number(payload, "median"),
            standard_deviation=_optional_number(payload, "standard_deviation"),
        )


@dataclass(frozen=True, slots=True)
class FrequentValue:
    """One value and how often it occurs. ``value`` stays as the backend sent it."""

    value: Any
    count: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "FrequentValue":
        return cls(value=payload.get("value"), count=_required_count(payload, "count"))


@dataclass(frozen=True, slots=True)
class CategoricalStatistics:
    """Distinct count and the most frequent values of a non-numeric column."""

    unique_count: int
    most_frequent_values: tuple[FrequentValue, ...]

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "CategoricalStatistics":
        entries = _required_entries(payload, "most_frequent_values")
        values: list[FrequentValue] = []
        for entry in entries:
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="a frequent value is not an object",
                )
            values.append(FrequentValue.from_payload(entry))
        return cls(
            unique_count=_required_count(payload, "unique_count"),
            most_frequent_values=tuple(values),
        )


@dataclass(frozen=True, slots=True)
class OutlierSummary:
    """How many values fall outside the interquartile bounds."""

    count: int
    lower_bound: float | None
    upper_bound: float | None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "OutlierSummary":
        return cls(
            count=_required_count(payload, "count"),
            lower_bound=_optional_number(payload, "lower_bound"),
            upper_bound=_optional_number(payload, "upper_bound"),
        )


@dataclass(frozen=True, slots=True)
class ColumnQuality:
    """One column's quality facts, as profiling reported them."""

    name: str
    data_type: str
    missing_count: int
    missing_percentage: float
    numeric_statistics: NumericStatistics | None
    categorical_statistics: CategoricalStatistics | None
    outlier_summary: OutlierSummary | None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "ColumnQuality":
        numeric = _optional_object(payload, "numeric_statistics")
        categorical = _optional_object(payload, "categorical_statistics")
        outlier = _optional_object(payload, "outlier_summary")
        return cls(
            name=_required_text(payload, "name"),
            data_type=_required_text(payload, "data_type"),
            missing_count=_required_count(payload, "missing_count"),
            missing_percentage=_required_number(payload, "missing_percentage"),
            numeric_statistics=(
                None if numeric is None else NumericStatistics.from_payload(numeric)
            ),
            categorical_statistics=(
                None
                if categorical is None
                else CategoricalStatistics.from_payload(categorical)
            ),
            outlier_summary=(
                None if outlier is None else OutlierSummary.from_payload(outlier)
            ),
        )


@dataclass(frozen=True, slots=True)
class CorrelationSummary:
    """A bounded correlation matrix over the numeric columns.

    The backend caps the matrix to a fixed number of numeric columns; the
    frontend renders exactly the cells it receives and never recomputes one.
    """

    available: bool
    columns: tuple[str, ...]
    truncated: bool
    matrix: dict[str, dict[str, float | None]] = field(default_factory=dict)

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "CorrelationSummary":
        available = _required_bool(payload, "available")
        columns = _text_tuple(payload.get("columns"), "columns")
        truncated = _required_bool(payload, "truncated")
        matrix = _correlation_matrix(payload.get("matrix"), columns, available)
        return cls(
            available=available,
            columns=columns,
            truncated=truncated,
            matrix=matrix,
        )


def _correlation_matrix(
    value: object,
    columns: tuple[str, ...],
    available: bool,
) -> dict[str, dict[str, float | None]]:
    """Validate the correlation cells against the columns the payload declares."""

    if not isinstance(value, dict):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail="correlation matrix is not an object"
        )
    parsed: dict[str, dict[str, float | None]] = {}
    for row_name, row in value.items():
        if not isinstance(row_name, str) or not isinstance(row, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="correlation row is malformed"
            )
        cells: dict[str, float | None] = {}
        for column_name, cell in row.items():
            if not isinstance(column_name, str):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="correlation column name is invalid",
                )
            if cell is None:
                cells[column_name] = None
                continue
            if isinstance(cell, bool) or not isinstance(cell, (int, float)):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="correlation value is not a number",
                )
            number = float(cell)
            if not math.isfinite(number):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="correlation value is not finite",
                )
            cells[column_name] = number
        parsed[row_name] = cells

    if not available:
        if parsed:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="unavailable correlation carries a matrix",
            )
        return parsed

    expected = set(columns)
    if set(parsed) != expected:
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE,
            detail="correlation rows do not match the declared columns",
        )
    for cells in parsed.values():
        if set(cells) != expected:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="correlation columns do not match the declared columns",
            )
    return parsed


@dataclass(frozen=True, slots=True)
class QualityWarning:
    """A bounded note about the dataset or about the report itself."""

    code: str
    message: str
    column: str | None

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "QualityWarning":
        return cls(
            code=_required_text(payload, "code"),
            message=_required_text(payload, "message"),
            column=_optional_text(payload, "column"),
        )


@dataclass(frozen=True, slots=True)
class QualityReport:
    """The backend's quality report for one stored dataset."""

    dataset_id: str
    row_count: int
    column_count: int
    missing: MissingSummary
    duplicates: DuplicateSummary
    columns: tuple[ColumnQuality, ...]
    correlation: CorrelationSummary
    warnings: tuple[QualityWarning, ...]

    @classmethod
    def from_payload(cls, payload: object) -> "QualityReport":
        """Validate a quality response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="quality payload is not an object"
            )
        columns_entries = _required_entries(payload, "columns")
        columns: list[ColumnQuality] = []
        for entry in columns_entries:
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="quality column is malformed"
                )
            columns.append(ColumnQuality.from_payload(entry))
        column_count = _required_count(payload, "column_count")
        if column_count != len(columns):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="quality column count does not match the columns sent",
            )
        warnings: list[QualityWarning] = []
        for entry in _required_entries(payload, "warnings"):
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="quality warning is malformed"
                )
            warnings.append(QualityWarning.from_payload(entry))
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            row_count=_required_count(payload, "row_count"),
            column_count=column_count,
            missing=MissingSummary.from_payload(_required_object(payload, "missing")),
            duplicates=DuplicateSummary.from_payload(
                _required_object(payload, "duplicates")
            ),
            columns=tuple(columns),
            correlation=CorrelationSummary.from_payload(
                _required_object(payload, "correlation")
            ),
            warnings=tuple(warnings),
        )


# ---------------------------------------------------------------------------
# Preparation
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class PreviewDimensions:
    """A row and column count, for the source or the prepared result."""

    row_count: int
    column_count: int

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PreviewDimensions":
        return cls(
            row_count=_required_count(payload, "row_count"),
            column_count=_required_count(payload, "column_count"),
        )


@dataclass(frozen=True, slots=True)
class PreparationEffect:
    """What one operation did, in counts and column names only."""

    kind: str
    rows_before: int
    rows_after: int
    columns_before: tuple[str, ...]
    columns_after: tuple[str, ...]

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PreparationEffect":
        return cls(
            kind=_required_text(payload, "kind"),
            rows_before=_required_count(payload, "rows_before"),
            rows_after=_required_count(payload, "rows_after"),
            columns_before=_text_tuple(payload.get("columns_before"), "columns_before"),
            columns_after=_text_tuple(payload.get("columns_after"), "columns_after"),
        )


@dataclass(frozen=True, slots=True)
class PreviewWarning:
    """A note about the preview itself, such as a truncated sample."""

    code: str
    message: str

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "PreviewWarning":
        return cls(
            code=_required_text(payload, "code"),
            message=_required_text(payload, "message"),
        )


@dataclass(frozen=True, slots=True)
class PreparationPreview:
    """The deterministic result of a plan, without persisting anything."""

    dataset_id: str
    plan_hash: str
    source: PreviewDimensions
    result: PreviewDimensions
    columns: tuple[DatasetColumnSchema, ...]
    rows: tuple[dict[str, Any], ...]
    returned_rows: int
    truncated: bool
    effects: tuple[PreparationEffect, ...]
    warnings: tuple[PreviewWarning, ...]

    @classmethod
    def from_payload(cls, payload: object) -> "PreparationPreview":
        """Validate a preview response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preparation preview is not an object",
            )
        columns_payload = _required_entries(payload, "columns")
        columns: list[DatasetColumnSchema] = []
        for entry in columns_payload:
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="preview column is malformed"
                )
            kind = _required_text(entry, "kind")
            if kind not in SCHEMA_KINDS:
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="preview column kind is not one the frontend knows",
                )
            columns.append(
                DatasetColumnSchema(name=_required_text(entry, "name"), kind=kind)
            )
        names = tuple(column.name for column in columns)
        rows = tuple(
            _preview_row(entry, names) for entry in _required_entries(payload, "rows")
        )
        returned = _required_count(payload, "returned_rows")
        _row_count_matches(returned, rows, "returned_rows")
        effects: list[PreparationEffect] = []
        for entry in _required_entries(payload, "effects"):
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="preview effect is malformed"
                )
            effects.append(PreparationEffect.from_payload(entry))
        warnings: list[PreviewWarning] = []
        for entry in _required_entries(payload, "warnings"):
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="preview warning is malformed"
                )
            warnings.append(PreviewWarning.from_payload(entry))
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            plan_hash=_required_text(payload, "plan_hash"),
            source=PreviewDimensions.from_payload(_required_object(payload, "source")),
            result=PreviewDimensions.from_payload(_required_object(payload, "result")),
            columns=tuple(columns),
            rows=rows,
            returned_rows=returned,
            truncated=_required_bool(payload, "truncated"),
            effects=tuple(effects),
            warnings=tuple(warnings),
        )


@dataclass(frozen=True, slots=True)
class PreparationApplyResult:
    """The version an apply produced, or the one it replayed.

    ``created`` is derived from the HTTP status: 201 means a new version was
    stored, 200 means an identical earlier apply was replayed. The UI needs the
    difference to tell the user whether anything new exists.
    """

    dataset_id: str
    parent_dataset_id: str
    plan_hash: str
    operation_id: str
    created: bool
    source: PreviewDimensions
    result: PreviewDimensions
    effects: tuple[PreparationEffect, ...]

    @classmethod
    def from_payload(cls, payload: object) -> "PreparationApplyResult":
        """Validate an apply response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="apply response is not an object"
            )
        effects: list[PreparationEffect] = []
        for entry in _required_entries(payload, "effects"):
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="apply effect is malformed"
                )
            effects.append(PreparationEffect.from_payload(entry))
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            parent_dataset_id=_required_text(payload, "parent_dataset_id"),
            plan_hash=_required_text(payload, "plan_hash"),
            operation_id=_required_text(payload, "operation_id"),
            created=_required_bool(payload, "created"),
            source=PreviewDimensions.from_payload(_required_object(payload, "source")),
            result=PreviewDimensions.from_payload(_required_object(payload, "result")),
            effects=tuple(effects),
        )


@dataclass(frozen=True, slots=True)
class PreparationProposal:
    """One AI preparation proposal: a strict plan or an explicit refusal."""

    status: str
    plan: dict[str, Any] | None = None
    reason_code: str | None = None

    @classmethod
    def from_payload(cls, payload: object) -> "PreparationProposal":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preparation proposal is not an object",
            )
        status = _required_text(payload, "status")
        if status == "unsupported":
            reason = _required_text(payload, "reason_code")
            if reason not in UNSUPPORTED_REASONS:
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="unsupported reason is not one the frontend knows",
                )
            return cls(status=status, reason_code=reason)
        if status != "planned":
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preparation proposal status is invalid",
            )
        plan = payload.get("plan")
        if not isinstance(plan, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preparation proposal plan is missing",
            )
        operations = plan.get("operations")
        if (
            not isinstance(operations, list)
            or not operations
            or any(not isinstance(operation, dict) for operation in operations)
        ):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preparation proposal operations are invalid",
            )
        return cls(status=status, plan=dict(plan))


@dataclass(frozen=True, slots=True)
class DatasetVersion:
    """One entry in a dataset's version chain."""

    dataset_id: str
    parent_dataset_id: str | None
    plan_hash: str | None
    operation_id: str | None
    created_at: str
    is_source: bool

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> "DatasetVersion":
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            parent_dataset_id=_optional_text(payload, "parent_dataset_id"),
            plan_hash=_optional_text(payload, "plan_hash"),
            operation_id=_optional_text(payload, "operation_id"),
            created_at=_required_text(payload, "created_at"),
            is_source=_required_bool(payload, "is_source"),
        )


@dataclass(frozen=True, slots=True)
class DatasetVersions:
    """A dataset's version chain, oldest first."""

    dataset_id: str
    complete: bool
    versions: tuple[DatasetVersion, ...]

    @property
    def source(self) -> DatasetVersion | None:
        """The uploaded dataset that begins the chain, when it is still live."""

        for version in self.versions:
            if version.is_source:
                return version
        return None

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetVersions":
        """Validate a versions response, rejecting anything unexpected."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="versions payload is not an object"
            )
        versions: list[DatasetVersion] = []
        for entry in _required_entries(payload, "versions"):
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="version entry is malformed"
                )
            versions.append(DatasetVersion.from_payload(entry))
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            complete=_required_bool(payload, "complete"),
            versions=tuple(versions),
        )


@dataclass(frozen=True, slots=True)
class AskFilter:
    """One applied filter. The bound value is deliberately not exposed."""

    column: str
    operator: str


@dataclass(frozen=True, slots=True)
class AskDateGrouping:
    """A date column grouped to a granularity, as the backend reports it.

    The output column is named ``<column>_<granularity>``; knowing that lets
    the view recognise the derived column without guessing from its name.
    """

    column: str
    granularity: str

    @classmethod
    def from_payload(cls, payload: object) -> "AskDateGrouping":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="date grouping is not an object"
            )
        granularity = _required_text(payload, "granularity")
        if granularity not in DATE_GRANULARITIES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="date granularity is not one the frontend knows",
            )
        return cls(column=_required_text(payload, "column"), granularity=granularity)


@dataclass(frozen=True, slots=True)
class AskAggregation:
    """One aggregate in the plan summary. ``column`` is null for ``count(*)``."""

    function: str
    column: str | None

    @classmethod
    def from_payload(cls, payload: object) -> "AskAggregation":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="aggregation is not an object"
            )
        function = _required_text(payload, "function")
        if function not in AGGREGATION_FUNCTIONS:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="aggregation function is not one the frontend knows",
            )
        column = payload.get("column")
        if column is not None and (not isinstance(column, str) or not column):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="aggregation column is invalid"
            )
        return cls(function=function, column=column)


@dataclass(frozen=True, slots=True)
class AskSort:
    """One ordering term from the plan summary."""

    column: str
    direction: str

    @classmethod
    def from_payload(cls, payload: object) -> "AskSort":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="sort term is not an object"
            )
        direction = _required_text(payload, "direction")
        if direction not in SORT_DIRECTIONS:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="sort direction is not one the frontend knows",
            )
        return cls(column=_required_text(payload, "column"), direction=direction)


@dataclass(frozen=True, slots=True)
class AskPlanSummary:
    """The public plan the answered envelope carries.

    This is a *summary*, not an executable plan: filter values were already
    removed by the backend, so nothing here can re-run the analysis.
    """

    operation: str
    column: str | None
    aggregations: tuple[AskAggregation, ...]
    group_by: tuple[str, ...]
    date_grouping: AskDateGrouping | None
    filters: tuple[AskFilter, ...]
    sort: tuple[AskSort, ...]
    limit: int

    @classmethod
    def from_payload(cls, payload: object) -> "AskPlanSummary":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="plan summary is not an object"
            )
        aggregations_payload = payload.get("aggregations")
        if not isinstance(aggregations_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="plan aggregations are missing"
            )
        filters_payload = payload.get("filters")
        if not isinstance(filters_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="plan filters are missing"
            )
        sort_payload = payload.get("sort")
        if not isinstance(sort_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="plan sort terms are missing"
            )
        grouping = payload.get("date_grouping")
        column = payload.get("column")
        if column is not None and (not isinstance(column, str) or not column):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="plan column is invalid"
            )
        limit = _required_count(payload, "limit")
        if limit < 1:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="plan limit is invalid"
            )
        return cls(
            operation=_required_text(payload, "operation"),
            column=column,
            aggregations=tuple(
                AskAggregation.from_payload(entry) for entry in aggregations_payload
            ),
            group_by=_text_list(payload, "group_by"),
            date_grouping=(
                None if grouping is None else AskDateGrouping.from_payload(grouping)
            ),
            filters=tuple(_filter_from_payload(entry) for entry in filters_payload),
            sort=tuple(AskSort.from_payload(entry) for entry in sort_payload),
            limit=limit,
        )


def _filter_from_payload(payload: object) -> "AskFilter":
    """Read one applied filter: column and operator, never the bound value."""

    if not isinstance(payload, dict):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail="analysis filter is malformed"
        )
    return AskFilter(
        column=_required_text(payload, "column"),
        operator=_required_text(payload, "operator"),
    )


@dataclass(frozen=True, slots=True)
class AskAnalysis:
    """The backend's deterministic result, projected onto what the UI shows.

    Every value here is computed by the backend's engine. The frontend never
    derives, corrects, or re-aggregates a number: it only carries these fields
    to the view.
    """

    operation: str
    columns_used: tuple[str, ...]
    group_by: tuple[str, ...]
    filters_applied: tuple[AskFilter, ...]
    source_row_count: int
    matched_row_count: int
    result_row_count: int
    rows: tuple[dict[str, Any], ...]
    truncated: bool
    row_limit: int
    evidence: tuple[str, ...]
    limitations: tuple[str, ...]
    #: Present on every answered payload the backend sends today; defaulted so
    #: an older response without it still renders instead of failing.
    date_grouping: AskDateGrouping | None = None

    @classmethod
    def from_payload(cls, payload: object) -> "AskAnalysis":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="analysis payload is not an object"
            )
        rows_payload = payload.get("rows")
        if not isinstance(rows_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="analysis rows are missing"
            )
        rows: list[dict[str, Any]] = []
        for entry in rows_payload:
            if not isinstance(entry, dict):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE, detail="analysis row is not an object"
                )
            rows.append(dict(entry))
        filters_payload = payload.get("filters_applied")
        if not isinstance(filters_payload, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="analysis filters are missing",
            )
        filters = [_filter_from_payload(entry) for entry in filters_payload]
        grouping = payload.get("date_grouping")
        if grouping is not None and not isinstance(grouping, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="analysis date grouping is malformed",
            )
        truncated = payload.get("truncated")
        if not isinstance(truncated, bool):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="analysis truncated flag is invalid"
            )
        result_count = _required_count(payload, "result_row_count")
        if result_count != len(rows):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="analysis row count does not match the rows sent",
            )
        return cls(
            operation=_required_text(payload, "operation"),
            columns_used=_text_list(payload, "columns_used"),
            group_by=_text_list(payload, "group_by"),
            filters_applied=tuple(filters),
            source_row_count=_required_count(payload, "source_row_count"),
            matched_row_count=_required_count(payload, "matched_row_count"),
            result_row_count=result_count,
            rows=tuple(rows),
            truncated=truncated,
            row_limit=_required_count(payload, "row_limit"),
            evidence=_text_list(payload, "evidence"),
            limitations=_text_list(payload, "limitations"),
            date_grouping=(
                None if grouping is None else AskDateGrouping.from_payload(grouping)
            ),
        )


@dataclass(frozen=True, slots=True)
class AskExplanation:
    """The verified explanation the backend rendered for this result."""

    text: str
    source: str
    verified: bool

    @classmethod
    def from_payload(cls, payload: object) -> "AskExplanation":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="explanation is not an object"
            )
        source = _required_text(payload, "source")
        if source not in _EXPLANATION_SOURCES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="explanation source is not one the frontend knows",
            )
        verified = payload.get("verified")
        if not isinstance(verified, bool):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="explanation verified flag is invalid"
            )
        return cls(text=_required_text(payload, "text"), source=source, verified=verified)


_EXPLANATION_SOURCES = frozenset({"ai_assisted", "deterministic_fallback"})


@dataclass(frozen=True, slots=True)
class AskAnswer:
    """One of the two ``/ask`` envelopes: answered or explicitly unsupported."""

    status: str
    analysis: AskAnalysis | None = None
    explanation: AskExplanation | None = None
    reason_code: str | None = None
    #: The value-free plan summary. Display metadata only: it cannot re-run the
    #: analysis, and a payload without it still renders.
    plan: AskPlanSummary | None = None

    @property
    def answered(self) -> bool:
        return self.status == "answered"

    @classmethod
    def from_payload(cls, payload: object) -> "AskAnswer":
        """Validate the discriminated union without trusting either branch."""

        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="ask payload is not an object"
            )
        status = _required_text(payload, "status")
        if status == "unsupported":
            reason = _required_text(payload, "reason_code")
            if reason not in UNSUPPORTED_REASONS:
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="unsupported reason is not one the frontend knows",
                )
            return cls(status=status, reason_code=reason)
        if status != "answered":
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="ask status is not one the API defines"
            )
        plan_payload = payload.get("plan")
        return cls(
            status=status,
            analysis=AskAnalysis.from_payload(payload.get("analysis")),
            explanation=AskExplanation.from_payload(payload.get("explanation")),
            plan=(
                None
                if plan_payload is None
                else AskPlanSummary.from_payload(plan_payload)
            ),
        )


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One prior turn returned by the backend conversation context endpoint."""

    question: str
    assistant: str

    @classmethod
    def from_payload(cls, payload: object) -> "ConversationTurn":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="conversation turn is not an object",
            )
        return cls(
            question=_required_text(payload, "question"),
            assistant=_required_text(payload, "assistant"),
        )


@dataclass(frozen=True, slots=True)
class ConversationView:
    """The bounded conversation context active for one dataset."""

    dataset_id: str
    turns: tuple[ConversationTurn, ...]

    @classmethod
    def from_payload(cls, payload: object) -> "ConversationView":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="conversation payload is not an object",
            )
        dataset_id = _required_text(payload, "dataset_id")
        raw_turns = payload.get("turns")
        if not isinstance(raw_turns, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="conversation turns are missing",
            )
        turns = tuple(ConversationTurn.from_payload(entry) for entry in raw_turns)
        return cls(dataset_id=dataset_id, turns=turns)


INSIGHT_CATEGORIES = frozenset(
    {"data_quality", "statistical_pattern", "business_insight"}
)
INSIGHT_SEVERITIES = frozenset({"high", "medium", "low"})
INSIGHT_CONFIDENCES = frozenset({"high", "medium", "low"})
NARRATIVE_SOURCES = frozenset({"ai_assisted", "deterministic_fallback"})


@dataclass(frozen=True, slots=True)
class InsightEvidence:
    metric: str
    value: int | float | str | None
    unit: str | None = None

    @classmethod
    def from_payload(cls, payload: object) -> "InsightEvidence":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight evidence is not an object"
            )
        raw_value = payload.get("value")
        if isinstance(raw_value, bool) or not isinstance(
            raw_value, (int, float, str, type(None))
        ):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight evidence value is invalid"
            )
        if isinstance(raw_value, float) and not math.isfinite(raw_value):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight evidence value is invalid"
            )
        unit = payload.get("unit")
        if unit is not None and (not isinstance(unit, str) or not unit):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight evidence unit is invalid"
            )
        return cls(
            metric=_required_text(payload, "metric"),
            value=raw_value,
            unit=unit,
        )


@dataclass(frozen=True, slots=True)
class Insight:
    id: str
    category: str
    kind: str
    title: str
    description: str
    severity: str
    confidence: str
    confidence_note: str
    columns: tuple[str, ...]
    evidence: tuple[InsightEvidence, ...]
    sample_size: int
    scope: str
    detection_method: str
    suggested_action: str

    @classmethod
    def from_payload(cls, payload: object) -> "Insight":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight is not an object"
            )
        category = _required_text(payload, "category")
        if category not in INSIGHT_CATEGORIES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight category is unknown"
            )
        severity = _required_text(payload, "severity")
        if severity not in INSIGHT_SEVERITIES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight severity is unknown"
            )
        confidence = _required_text(payload, "confidence")
        if confidence not in INSIGHT_CONFIDENCES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight confidence is unknown"
            )
        columns_raw = payload.get("columns")
        if not isinstance(columns_raw, list) or any(
            not isinstance(column, str) or not column for column in columns_raw
        ):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight columns are invalid"
            )
        evidence_raw = payload.get("evidence")
        if not isinstance(evidence_raw, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight evidence is missing"
            )
        return cls(
            id=_required_text(payload, "id"),
            category=category,
            kind=_required_text(payload, "kind"),
            title=_required_text(payload, "title"),
            description=_required_text(payload, "description"),
            severity=severity,
            confidence=confidence,
            confidence_note=_required_text(payload, "confidence_note"),
            columns=tuple(columns_raw),
            evidence=tuple(
                InsightEvidence.from_payload(entry) for entry in evidence_raw
            ),
            sample_size=_required_count(payload, "sample_size"),
            scope=_required_text(payload, "scope"),
            detection_method=_required_text(payload, "detection_method"),
            suggested_action=_required_text(payload, "suggested_action"),
        )


@dataclass(frozen=True, slots=True)
class InsightLimits:
    max_insights: int
    max_columns_scanned: int
    max_correlation_columns: int
    insights_truncated: bool
    columns_truncated: bool

    @classmethod
    def from_payload(cls, payload: object) -> "InsightLimits":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight limits are not an object"
            )
        return cls(
            max_insights=_required_count(payload, "max_insights"),
            max_columns_scanned=_required_count(payload, "max_columns_scanned"),
            max_correlation_columns=_required_count(
                payload, "max_correlation_columns"
            ),
            insights_truncated=_required_bool(payload, "insights_truncated"),
            columns_truncated=_required_bool(payload, "columns_truncated"),
        )


@dataclass(frozen=True, slots=True)
class DatasetInsights:
    dataset_id: str
    row_count: int
    column_count: int
    insights: tuple[Insight, ...]
    limits: InsightLimits
    limitations: tuple[str, ...]

    @classmethod
    def from_payload(cls, payload: object) -> "DatasetInsights":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insights payload is not an object"
            )
        insights_raw = payload.get("insights")
        if not isinstance(insights_raw, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insights list is missing"
            )
        limitations_raw = payload.get("limitations")
        if not isinstance(limitations_raw, list) or any(
            not isinstance(item, str) for item in limitations_raw
        ):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="insight limitations are invalid"
            )
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            row_count=_required_count(payload, "row_count"),
            column_count=_required_count(payload, "column_count"),
            insights=tuple(Insight.from_payload(entry) for entry in insights_raw),
            limits=InsightLimits.from_payload(payload.get("limits")),
            limitations=tuple(limitations_raw),
        )


@dataclass(frozen=True, slots=True)
class InsightNarrativeItem:
    insight_id: str
    explanation: str
    suggested_action: str | None = None

    @classmethod
    def from_payload(cls, payload: object) -> "InsightNarrativeItem":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative item is not an object",
            )
        action = payload.get("suggested_action")
        if action is not None and (not isinstance(action, str) or not action):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative action is invalid",
            )
        return cls(
            insight_id=_required_text(payload, "insight_id"),
            explanation=_required_text(payload, "explanation"),
            suggested_action=action,
        )


@dataclass(frozen=True, slots=True)
class InsightNarrative:
    headline: str
    overview: str
    insights: tuple[InsightNarrativeItem, ...]
    follow_up_questions: tuple[str, ...]
    source: str
    verified: bool

    @classmethod
    def from_payload(cls, payload: object) -> "InsightNarrative":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative is not an object",
            )
        source = _required_text(payload, "source")
        if source not in NARRATIVE_SOURCES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative source is unknown",
            )
        verified = _required_bool(payload, "verified")
        if not verified:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative must be verified",
            )
        items_raw = payload.get("insights")
        if not isinstance(items_raw, list):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative items are missing",
            )
        questions_raw = payload.get("follow_up_questions")
        if not isinstance(questions_raw, list) or any(
            not isinstance(item, str) or not item for item in questions_raw
        ):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative follow-up questions are invalid",
            )
        return cls(
            headline=_required_text(payload, "headline"),
            overview=_required_text(payload, "overview"),
            insights=tuple(
                InsightNarrativeItem.from_payload(entry) for entry in items_raw
            ),
            follow_up_questions=tuple(questions_raw),
            source=source,
            verified=verified,
        )


@dataclass(frozen=True, slots=True)
class InsightNarrativeResult:
    dataset_id: str
    narrative: InsightNarrative

    @classmethod
    def from_payload(cls, payload: object) -> "InsightNarrativeResult":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative response is not an object",
            )
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            narrative=InsightNarrative.from_payload(payload.get("narrative")),
        )


def _text_list(payload: dict[str, Any], key: str) -> tuple[str, ...]:
    value = payload.get(key)
    if not isinstance(value, list):
        raise FrontendError(
            ErrorKind.INVALID_RESPONSE, detail=f"analysis field {key} is not a list"
        )
    for entry in value:
        if not isinstance(entry, str):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail=f"analysis field {key} has a non-string"
            )
    return tuple(value)


@dataclass(frozen=True, slots=True)
class AnalysisExecution:
    """How the deterministic engine produced one result.

    ``sql`` is compiler-generated and contains only placeholders, never bound
    filter values. ``parameter_count`` keeps the shape without disclosing one.
    """

    engine: str
    duration_ms: float
    sql: str
    parameter_count: int
    row_limit: int
    truncated: bool

    @classmethod
    def from_payload(cls, payload: object) -> "AnalysisExecution":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="execution payload is not an object"
            )
        duration_ms = _required_number(payload, "duration_ms")
        if not math.isfinite(duration_ms) or duration_ms < 0:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="execution duration is invalid"
            )
        row_limit = _required_count(payload, "row_limit")
        if row_limit < 1:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="execution row limit is invalid"
            )
        return cls(
            engine=_required_text(payload, "engine"),
            duration_ms=duration_ms,
            sql=_required_text(payload, "sql"),
            parameter_count=_required_count(payload, "parameter_count"),
            row_limit=row_limit,
            truncated=_required_bool(payload, "truncated"),
        )


@dataclass(frozen=True, slots=True)
class DeterministicAnalysis:
    """One ``POST /datasets/{id}/analysis`` response.

    ``analysis`` is the same projection an AI answer carries, so the same
    table, chart, and scope rendering present it. ``execution`` keeps the
    generated statement so the plan and computation can be inspected. No
    explanation text is attached: a deterministic run has no model-written
    explanation and the UI must not imply one.
    """

    dataset_id: str
    analysis: AskAnalysis
    execution: AnalysisExecution

    @classmethod
    def from_payload(cls, payload: object) -> "DeterministicAnalysis":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="analysis payload is not an object"
            )
        execution = AnalysisExecution.from_payload(payload.get("execution"))
        # The analysis endpoint carries truncation and the row limit inside
        # ``execution``; the shared projection reads them at the top level.
        normalized = dict(payload)
        normalized["truncated"] = execution.truncated
        normalized["row_limit"] = execution.row_limit
        analysis = AskAnalysis.from_payload(normalized)
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            analysis=analysis,
            execution=execution,
        )


@dataclass(frozen=True, slots=True)
class AnalysisPlanValidation:
    """The backend's dataset-aware verdict on one analysis plan."""

    dataset_id: str
    valid: bool
    reason: str | None = None

    @classmethod
    def from_payload(cls, payload: object) -> "AnalysisPlanValidation":
        if not isinstance(payload, dict):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="analysis validation payload is not an object",
            )
        return cls(
            dataset_id=_required_text(payload, "dataset_id"),
            valid=_required_bool(payload, "valid"),
            reason=_optional_text(payload, "reason"),
        )


@dataclass(frozen=True, slots=True)
class DatasetDownload:
    """One downloaded dataset snapshot, as returned by the export endpoint."""

    dataset_id: str
    file_format: str
    filename: str
    media_type: str
    data: bytes


@dataclass(frozen=True, slots=True)
class ReportDownload:
    """One generated PDF report and the safe metadata returned with it."""

    dataset_id: str
    filename: str
    media_type: str
    data: bytes
    content_length: int
    page_count: int | None = None
    sections: tuple[str, ...] = ()


REPORT_SECTION_KEYS = frozenset(
    {
        "cover",
        "executive_summary",
        "dataset",
        "data_quality",
        "descriptive_metrics",
        "analyses",
        "insights",
        "narrative",
        "methodology",
    }
)


_EXPORT_FORMATS = frozenset({"csv", "xlsx"})
_EXPORT_MEDIA_TYPES = {
    "csv": "text/csv",
    "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}
#: Hard ceiling on a downloaded snapshot kept in memory. The backend bounds the
#: file itself; this protects the browser process from an oversized response.
MAX_DOWNLOAD_BYTES = 64 * 1024 * 1024

_CONTENT_DISPOSITION_STAR = re.compile(
    r"filename\*\s*=\s*UTF-8''([^;]+)", flags=re.IGNORECASE
)
_CONTENT_DISPOSITION_PLAIN = re.compile(
    r'filename\s*=\s*"([^"]+)"', flags=re.IGNORECASE
)


def _download_filename(header: object, file_format: str) -> str:
    """Read the server's suggested name, reduced to a safe path segment."""

    fallback = f"dataset.{file_format}"
    if not isinstance(header, str):
        return fallback
    match = _CONTENT_DISPOSITION_STAR.search(header)
    if match is not None:
        raw = unquote(match.group(1))
    else:
        plain = _CONTENT_DISPOSITION_PLAIN.search(header)
        raw = plain.group(1) if plain is not None else ""
    safe = sanitize_filename(raw, fallback=fallback)
    suffix = f".{file_format}"
    if not safe.lower().endswith(suffix):
        safe = sanitize_filename(f"{safe}{suffix}", fallback=fallback)
    return safe


def _content_type_for(filename: str) -> str:
    """Pick the multipart content type from the filename suffix."""

    suffix = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    return {
        "csv": "text/csv",
        "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    }.get(suffix, "application/octet-stream")


def normalize_base_url(value: str) -> str:
    """Validate a backend URL and return it without a trailing slash.

    Credentials, queries, and fragments are rejected rather than stripped: a
    URL carrying a secret must fail loudly instead of being displayed.
    """

    if not isinstance(value, str):
        raise FrontendError(ErrorKind.CONFIGURATION, detail="base url is not text")
    candidate = value.strip()
    if not candidate or any(character.isspace() for character in candidate):
        raise FrontendError(ErrorKind.CONFIGURATION, detail="base url is blank")

    try:
        parts = urlsplit(candidate)
        port = parts.port
    except ValueError:
        raise FrontendError(
            ErrorKind.CONFIGURATION, detail="base url is malformed"
        ) from None

    if parts.scheme not in _ALLOWED_SCHEMES or not parts.hostname:
        raise FrontendError(
            ErrorKind.CONFIGURATION, detail="base url must be absolute http(s)"
        )
    if parts.username is not None or parts.password is not None:
        raise FrontendError(
            ErrorKind.CONFIGURATION, detail="base url must not contain credentials"
        )
    if parts.query or parts.fragment:
        raise FrontendError(
            ErrorKind.CONFIGURATION, detail="base url must not contain a query"
        )
    if port is not None and not 0 < port < 65536:
        raise FrontendError(ErrorKind.CONFIGURATION, detail="base url port is invalid")

    return candidate.rstrip("/")


def resolve_base_url(env: Mapping[str, str] | None = None) -> str:
    """Resolve the configured backend URL, falling back to localhost."""

    source = os.environ if env is None else env
    raw = source.get(BASE_URL_ENV, "")
    return normalize_base_url(raw.strip() or DEFAULT_BASE_URL)


class ApiClient:
    """A short-lived HTTP client for the DataPilot API.

    Use it as a context manager so the underlying connection pool is always
    closed, including when a request raises.
    """

    def __init__(
        self,
        base_url: str | None = None,
        *,
        timeout_seconds: float = READ_TIMEOUT_SECONDS,
        transport: httpx.BaseTransport | None = None,
        env: Mapping[str, str] | None = None,
    ) -> None:
        if timeout_seconds <= 0:
            raise FrontendError(
                ErrorKind.CONFIGURATION, detail="timeout must be positive"
            )
        self.base_url = (
            normalize_base_url(base_url) if base_url is not None else resolve_base_url(env)
        )
        self._closed = False
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                timeout_seconds,
                connect=CONNECT_TIMEOUT_SECONDS,
                write=WRITE_TIMEOUT_SECONDS,
                pool=POOL_TIMEOUT_SECONDS,
            ),
            transport=transport,
            follow_redirects=False,
        )

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        """Close the connection pool. Safe to call more than once."""

        if self._closed:
            return
        self._closed = True
        self._client.close()

    @property
    def closed(self) -> bool:
        return self._closed

    def __enter__(self) -> "ApiClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    # -- endpoints ---------------------------------------------------------

    def health(self) -> HealthStatus:
        """Return the backend health, or raise :class:`FrontendError`."""

        payload = self._request_json("GET", "/health")
        if (
            not isinstance(payload, dict)
            or payload.get("status") != "ok"
            or not isinstance(payload.get("service"), str)
            or not payload["service"].strip()
        ):
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="health payload has no status"
            )
        return HealthStatus(status="ok", service=payload["service"])

    def upload_dataset(
        self,
        filename: str,
        content: bytes,
        *,
        content_type: str | None = None,
    ) -> DatasetMetadata:
        """Upload one file and return its metadata.

        File validity is the backend's decision: the client forwards the bytes
        and maps the response, including format, size, and capacity errors.
        """

        if not isinstance(filename, str) or not filename.strip():
            raise ValueError("filename must be a non-empty string")
        if not isinstance(content, (bytes, bytearray)):
            raise ValueError("content must be bytes")

        files = {
            "file": (
                filename,
                bytes(content),
                content_type or _content_type_for(filename),
            )
        }
        payload = self._request_json("POST", "/datasets", files=files)
        return DatasetMetadata.from_payload(payload)

    def delete_dataset(self, dataset_id: str) -> None:
        """Delete one dataset. Raises :class:`FrontendError` on failure."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")

        response = self._send(
            "DELETE", f"/datasets/{quote(dataset_id, safe='')}"
        )
        self._require_success(response)

    def ask_dataset(self, dataset_id: str, question: str) -> AskAnswer:
        """Plan, execute, and explain one question about a dataset.

        The backend runs the whole pipeline: the model proposes a plan, the
        engine executes it deterministically, and the explanation is validated
        against the computed result. The frontend sends the question and renders
        whatever comes back — it never computes or corrects a value.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")

        payload = self._request_json(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/ask",
            json={"question": question},
        )
        return AskAnswer.from_payload(payload)

    def get_conversation(self, dataset_id: str) -> ConversationView:
        """Return the bounded conversation context active for one dataset."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        payload = self._request_json(
            "GET",
            f"/datasets/{quote(dataset_id, safe='')}/conversation",
        )
        view = ConversationView.from_payload(payload)
        if view.dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="conversation dataset does not match the request",
            )
        return view

    def clear_conversation(self, dataset_id: str) -> None:
        """Clear conversation context for one dataset; history is untouched."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        response = self._send(
            "DELETE",
            f"/datasets/{quote(dataset_id, safe='')}/conversation",
        )
        self._require_success(response)

    def get_insights(self, dataset_id: str) -> DatasetInsights:
        """Fetch deterministic automatic insights for one stored dataset."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        payload = self._request_json(
            "GET",
            f"/datasets/{quote(dataset_id, safe='')}/insights",
        )
        result = DatasetInsights.from_payload(payload)
        if result.dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insights dataset does not match the request",
            )
        return result

    def generate_insight_narrative(self, dataset_id: str) -> InsightNarrative:
        """Generate the optional AI narrative over verified insights."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        payload = self._request_json(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/insights/narrative",
        )
        result = InsightNarrativeResult.from_payload(payload)
        if result.dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="insight narrative dataset does not match the request",
            )
        return result.narrative

    def run_analysis(
        self,
        dataset_id: str,
        plan: Mapping[str, Any],
    ) -> DeterministicAnalysis:
        """Execute one explicit analysis plan on the deterministic engine.

        This is the same endpoint the AI pipeline executes against, reached
        without a model. The plan is validated and executed by the backend; the
        client only forwards the payload and validates the response identity.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("plan must be a non-empty mapping")

        payload = self._request_json(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/analysis",
            json=dict(plan),
        )
        result = DeterministicAnalysis.from_payload(payload)
        if result.dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="analysis dataset id does not match the request",
            )
        return result

    def validate_analysis_plan(
        self,
        dataset_id: str,
        plan: Mapping[str, Any],
    ) -> AnalysisPlanValidation:
        """Validate a plan against a dataset without executing it."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("plan must be a non-empty mapping")

        payload = self._request_json(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/analysis/validate",
            json=dict(plan),
        )
        validation = AnalysisPlanValidation.from_payload(payload)
        if validation.dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="analysis validation dataset id does not match the request",
            )
        return validation

    def download_dataset(
        self,
        dataset_id: str,
        file_format: str = "csv",
    ) -> DatasetDownload:
        """Download the stored dataset snapshot as CSV or XLSX.

        The backend decides the filename and media type; the client reduces the
        suggested name to a safe path segment and refuses an empty or oversized
        response rather than handing it to the browser.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if file_format not in _EXPORT_FORMATS:
            raise ValueError("file_format must be 'csv' or 'xlsx'")

        response = self._send(
            "GET",
            f"/datasets/{quote(dataset_id, safe='')}/export",
            params={"format": file_format},
        )
        self._require_success(response)
        data = response.content
        if not data:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="export response is empty"
            )
        if len(data) > MAX_DOWNLOAD_BYTES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="export response is too large"
            )
        media_type = (
            (response.headers.get("content-type") or "").split(";", 1)[0].strip()
            or _EXPORT_MEDIA_TYPES[file_format]
        )
        return DatasetDownload(
            dataset_id=dataset_id,
            file_format=file_format,
            filename=_download_filename(
                response.headers.get("content-disposition"), file_format
            ),
            media_type=media_type,
            data=data,
        )

    def generate_report_pdf(
        self,
        dataset_id: str,
        payload: Mapping[str, Any],
    ) -> ReportDownload:
        """Generate one PDF report from a strict backend report request.

        Only declarative report options and optional analysis plans are sent.
        The backend composes and renders the report; the client validates the
        binary response shape and reduces its headers to safe metadata.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(payload, Mapping) or not payload:
            raise ValueError("payload must be a non-empty mapping")
        response = self._send(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/reports/pdf",
            json=dict(payload),
        )
        self._require_success(response)
        media_type = (
            (response.headers.get("content-type") or "").split(";", 1)[0]
            .strip()
            .lower()
        )
        if media_type != "application/pdf":
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="report response is not a PDF"
            )
        data = response.content
        if not data:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="report response is empty"
            )
        if len(data) > MAX_DOWNLOAD_BYTES:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="report response is too large"
            )
        declared = response.headers.get("content-length")
        if declared is not None:
            try:
                expected = int(declared)
            except ValueError:
                expected = -1
            if expected != len(data):
                raise FrontendError(
                    ErrorKind.INVALID_RESPONSE,
                    detail="report length does not match the response",
                )

        raw_pages = response.headers.get("x-report-pages")
        try:
            page_count = int(raw_pages) if raw_pages is not None else None
        except ValueError:
            page_count = None
        if page_count is not None and page_count < 1:
            page_count = None
        raw_sections = response.headers.get("x-report-sections") or ""
        sections = tuple(
            part
            for part in raw_sections.split(",")
            if part in REPORT_SECTION_KEYS
        )
        return ReportDownload(
            dataset_id=dataset_id,
            filename=_download_filename(
                response.headers.get("content-disposition"), "pdf"
            ),
            media_type=media_type,
            data=data,
            content_length=len(data),
            page_count=page_count,
            sections=sections,
        )

    def get_preview(
        self,
        dataset_id: str,
        *,
        limit: int = PREVIEW_DEFAULT_LIMIT,
    ) -> DatasetPreview:
        """Return the first ``limit`` rows of a dataset.

        The backend defines the page as ``frame.head(limit)``: there is no
        offset and no cursor, so this is a preview, not pagination. ``limit``
        is clamped to the range the endpoint accepts.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")
        bounded = max(PREVIEW_MIN_LIMIT, min(PREVIEW_MAX_LIMIT, limit))
        payload = self._request_json(
            "GET",
            f"/datasets/{quote(dataset_id, safe='')}/preview",
            params={"limit": bounded},
        )
        return DatasetPreview.from_payload(payload)

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        """Return the column kinds the backend will accept in an analysis plan."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")

        payload = self._request_json(
            "GET", f"/datasets/{quote(dataset_id, safe='')}/schema"
        )
        return DatasetSchema.from_payload(payload)

    def get_dataset_metadata(self, dataset_id: str) -> DatasetMetadata:
        """Return one dataset's stored metadata.

        Used to make a derived version active without re-uploading anything: the
        identifier comes from an Apply response, and the backend is the only
        place that knows its row counts, columns, and expiry.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")

        payload = self._request_json("GET", f"/datasets/{quote(dataset_id, safe='')}")
        metadata = DatasetMetadata.from_payload(payload)
        if metadata.dataset_id != dataset_id:
            # Opening a version must never activate a different dataset than the
            # one the caller asked for, even if the backend answered with one.
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="metadata dataset id does not match the request",
            )
        return metadata

    def get_quality(self, dataset_id: str) -> QualityReport:
        """Return the backend's quality report for a dataset.

        Every number comes from the backend's profiling pass; the frontend
        renders them and never recomputes a count or a percentage.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")

        payload = self._request_json(
            "GET", f"/datasets/{quote(dataset_id, safe='')}/quality"
        )
        return QualityReport.from_payload(payload)

    def plan_preparation(
        self,
        dataset_id: str,
        question: str,
        *,
        current_plan: Mapping[str, Any] | None = None,
    ) -> PreparationProposal:
        """Ask the backend to propose a strict preparation plan without applying it."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(question, str) or not question.strip():
            raise ValueError("question must be a non-empty string")
        body: dict[str, Any] = {"question": question}
        if current_plan is not None:
            if not isinstance(current_plan, Mapping) or not current_plan:
                raise ValueError("current_plan must be a non-empty mapping")
            body["current_plan"] = dict(current_plan)
        payload = self._request_json(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/preparations/plan",
            json=body,
        )
        return PreparationProposal.from_payload(payload)

    def preview_preparation(
        self,
        dataset_id: str,
        plan: Mapping[str, Any],
        *,
        limit: int = PREVIEW_DEFAULT_LIMIT,
    ) -> PreparationPreview:
        """Run a preparation plan without storing anything.

        The request body is the plan itself — the endpoint takes no wrapper
        object. ``limit`` is clamped to the range the endpoint accepts.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("plan must be a non-empty mapping")
        if isinstance(limit, bool) or not isinstance(limit, int):
            raise ValueError("limit must be an integer")

        bounded = max(PREVIEW_MIN_LIMIT, min(PREVIEW_MAX_LIMIT, limit))
        payload = self._request_json(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/preparations/preview",
            params={"limit": bounded},
            json=dict(plan),
        )
        preview = PreparationPreview.from_payload(payload)
        if preview.dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="preview dataset id does not match the request",
            )
        return preview

    def apply_preparation(
        self,
        dataset_id: str,
        operation_id: str,
        plan: Mapping[str, Any],
    ) -> PreparationApplyResult:
        """Store a plan as a new immutable version and return its metadata.

        The body wraps the plan with the caller's operation identifier, which is
        what makes a retry idempotent. ``201`` means this call created a version;
        ``200`` means an identical earlier apply was replayed. Both are success,
        and the result records which one happened.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(operation_id, str) or not operation_id:
            raise ValueError("operation_id must be a non-empty string")
        if not isinstance(plan, Mapping) or not plan:
            raise ValueError("plan must be a non-empty mapping")

        response = self._send(
            "POST",
            f"/datasets/{quote(dataset_id, safe='')}/preparations/apply",
            json={"operation_id": operation_id, "plan": dict(plan)},
        )
        if response.status_code not in (200, 201):
            self._require_success(response)
            # A 2xx the contract does not define: refuse rather than guess.
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="apply returned an unknown status"
            )
        try:
            payload = response.json()
        except ValueError:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="apply response is not JSON"
            ) from None

        result = PreparationApplyResult.from_payload(payload)
        if result.parent_dataset_id != dataset_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="apply parent dataset id does not match the request",
            )
        if result.operation_id != operation_id:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="apply operation id does not match the request",
            )
        created = response.status_code == 201
        if result.created != created:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="apply status disagrees with its body",
            )
        return result

    def get_versions(self, dataset_id: str) -> DatasetVersions:
        """Return a dataset's version chain, oldest first."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")

        payload = self._request_json(
            "GET", f"/datasets/{quote(dataset_id, safe='')}/versions"
        )
        versions = DatasetVersions.from_payload(payload)
        if versions.dataset_id != dataset_id:
            # A chain for another dataset must never be rendered as this one's
            # history or offer its entries as version-switch targets.
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE,
                detail="versions dataset id does not match the request",
            )
        return versions

    # -- transport ---------------------------------------------------------
    def _send(self, method: str, path: str, **kwargs: Any) -> httpx.Response:
        """Perform one request, mapping transport failures to frontend errors."""

        try:
            return self._client.request(method, path, **kwargs)
        except httpx.TimeoutException:
            raise FrontendError(ErrorKind.TIMEOUT) from None
        except httpx.HTTPError:
            # Connection refused, DNS failure, protocol error: all mean the
            # backend could not be used, and none of the detail is user-safe.
            raise FrontendError(ErrorKind.UNAVAILABLE) from None

    def _require_success(self, response: httpx.Response) -> None:
        if not 200 <= response.status_code < 300:
            raise FrontendError(
                ErrorKind.HTTP,
                status_code=response.status_code,
                code=self._error_code(response),
            )

    def _request_json(self, method: str, path: str, **kwargs: Any) -> Any:
        """Send one request and return decoded JSON, mapping every failure."""

        response = self._send(method, path, **kwargs)
        self._require_success(response)
        try:
            return response.json()
        except ValueError:
            raise FrontendError(
                ErrorKind.INVALID_RESPONSE, detail="response is not JSON"
            ) from None

    @staticmethod
    def _error_code(response: httpx.Response) -> str | None:
        """Read only the machine code from an error body, never its text."""

        try:
            payload = response.json()
        except ValueError:
            return None
        if not isinstance(payload, dict):
            return None
        return safe_error_code(payload.get("error"))
