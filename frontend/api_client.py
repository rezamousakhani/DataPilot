"""HTTP access to the DataPilot backend.

The client is deliberately small: it owns transport, timeouts, status handling,
and response-shape checks for the endpoints the frontend uses. It contains no
product logic — no planning, no analysis, no dataset handling — so the backend
remains the only place those rules live.

One client instance belongs to one request or one Streamlit session. Nothing is
cached globally, because a process-wide client would be shared by every user.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote, urlsplit

import httpx

from frontend.errors import ErrorKind, FrontendError, safe_error_code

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
