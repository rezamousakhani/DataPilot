"""Preview and schema endpoints on the frontend client.

The bounds and shapes here are asserted against the backend source, not against
the frontend's own assumptions: ``GET /datasets/{id}/preview`` declares
``limit: Query(ge=1, le=100) = 20`` and returns ``dataset_id``, ``columns``,
``rows``, ``returned_rows``; ``GET /datasets/{id}/schema`` returns
``dataset_id``, ``row_count``, ``columns[{name, kind}]``.
"""

from __future__ import annotations

import httpx
import pytest

from frontend.api_client import (
    PREVIEW_DEFAULT_LIMIT,
    PREVIEW_MAX_LIMIT,
    PREVIEW_MIN_LIMIT,
    ApiClient,
    DatasetPreview,
    DatasetSchema,
)
from frontend.errors import ErrorKind, FrontendError

BASE_URL = "http://backend.test:8000"
DATASET_ID = "a" * 32


def _client(handler) -> ApiClient:
    return ApiClient(BASE_URL, transport=httpx.MockTransport(handler))


def _preview_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "columns": ["item", "price"],
        "rows": [{"item": "pen", "price": 2.5}, {"item": "book", "price": 4.0}],
        "returned_rows": 2,
    }
    payload.update(overrides)
    return payload


def _schema_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "row_count": 2,
        "columns": [
            {"name": "item", "kind": "string"},
            {"name": "price", "kind": "numeric"},
        ],
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Preview: request shape
# ---------------------------------------------------------------------------


def test_preview_calls_the_preview_path_with_a_limit() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["limit"] = request.url.params.get("limit")
        return httpx.Response(200, json=_preview_payload())

    with _client(handler) as client:
        preview = client.get_preview(DATASET_ID, limit=50)

    assert captured == {
        "method": "GET",
        "path": f"/datasets/{DATASET_ID}/preview",
        "limit": "50",
    }
    assert isinstance(preview, DatasetPreview)
    assert preview.dataset_id == DATASET_ID
    assert preview.columns == ("item", "price")
    assert preview.returned_rows == 2
    assert preview.rows[0] == {"item": "pen", "price": 2.5}


def test_preview_defaults_to_the_backend_default_limit() -> None:
    captured: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["limit"] = request.url.params.get("limit")
        return httpx.Response(200, json=_preview_payload())

    with _client(handler) as client:
        client.get_preview(DATASET_ID)

    assert captured["limit"] == str(PREVIEW_DEFAULT_LIMIT) == "20"


@pytest.mark.parametrize(
    ("requested", "sent"),
    [
        (0, PREVIEW_MIN_LIMIT),
        (-5, PREVIEW_MIN_LIMIT),
        (PREVIEW_MAX_LIMIT + 1, PREVIEW_MAX_LIMIT),
        (10_000, PREVIEW_MAX_LIMIT),
        (1, 1),
        (100, 100),
    ],
)
def test_preview_limit_is_clamped_to_the_endpoint_range(
    requested: int, sent: int
) -> None:
    captured: dict[str, str | None] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["limit"] = request.url.params.get("limit")
        return httpx.Response(200, json=_preview_payload())

    with _client(handler) as client:
        client.get_preview(DATASET_ID, limit=requested)

    assert captured["limit"] == str(sent)


def test_preview_quotes_the_dataset_id() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw_path"] = request.url.raw_path.decode()
        return httpx.Response(200, json=_preview_payload(dataset_id="a/b"))

    with _client(handler) as client:
        client.get_preview("a/b")

    assert captured["raw_path"].startswith("/datasets/a%2Fb/preview")


def test_preview_rejects_a_non_integer_or_empty_id() -> None:
    with _client(lambda _request: httpx.Response(200, json=_preview_payload())) as client:
        with pytest.raises(ValueError):
            client.get_preview("")
        with pytest.raises(ValueError):
            client.get_preview(DATASET_ID, limit=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            client.get_preview(DATASET_ID, limit="20")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Preview: malformed responses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "not an object",
        _preview_payload(dataset_id=""),
        _preview_payload(columns="item"),
        _preview_payload(columns=[1]),
        _preview_payload(columns=[""]),
        _preview_payload(rows="none"),
        _preview_payload(rows=[["pen", 2.5]]),
        # A row carrying a column the response never declared.
        _preview_payload(rows=[{"item": "pen", "surprise": 1}]),
        _preview_payload(returned_rows=3),
        _preview_payload(returned_rows=True),
        _preview_payload(returned_rows=-1),
        _preview_payload(returned_rows="2"),
    ],
)
def test_malformed_preview_responses_are_rejected(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_preview(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_preview_rejects_a_non_json_body() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>not json</html>")

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_preview(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_preview_accepts_an_empty_page() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_preview_payload(columns=[], rows=[], returned_rows=0),
        )

    with _client(handler) as client:
        preview = client.get_preview(DATASET_ID)

    assert preview.columns == ()
    assert preview.rows == ()
    assert preview.returned_rows == 0


def test_preview_keeps_null_cells_as_null() -> None:
    """A missing cell stays ``None``; the view decides how to show it."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_preview_payload(
                rows=[{"item": None, "price": None}], returned_rows=1
            ),
        )

    with _client(handler) as client:
        preview = client.get_preview(DATASET_ID)

    assert preview.rows[0] == {"item": None, "price": None}


# ---------------------------------------------------------------------------
# Preview: failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "dataset_not_found"),
        (500, "dataset_storage_error"),
    ],
)
def test_preview_maps_expected_failures(status: int, code: str) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": code, "message": "internal"})

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_preview(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == status
    assert excinfo.value.code == code
    assert "internal" not in str(excinfo.value)


def test_preview_maps_transport_failures() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with _client(timeout_handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_preview(DATASET_ID)
    assert excinfo.value.kind is ErrorKind.TIMEOUT

    def refused_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _client(refused_handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_preview(DATASET_ID)
    assert excinfo.value.kind is ErrorKind.UNAVAILABLE


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_schema_calls_the_schema_path_and_parses_kinds() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json=_schema_payload())

    with _client(handler) as client:
        schema = client.get_schema(DATASET_ID)

    assert captured == {"method": "GET", "path": f"/datasets/{DATASET_ID}/schema"}
    assert isinstance(schema, DatasetSchema)
    assert schema.dataset_id == DATASET_ID
    assert schema.row_count == 2
    assert [(column.name, column.kind) for column in schema.columns] == [
        ("item", "string"),
        ("price", "numeric"),
    ]


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "not an object",
        _schema_payload(dataset_id=""),
        _schema_payload(row_count=-1),
        _schema_payload(row_count="2"),
        _schema_payload(columns="item"),
        _schema_payload(columns=[1]),
        _schema_payload(columns=[{"name": "item"}]),
        # A kind outside the Literal the backend declares.
        _schema_payload(columns=[{"name": "item", "kind": "object"}]),
    ],
)
def test_malformed_schema_responses_are_rejected(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_schema(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_schema_maps_dataset_not_found() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "dataset_not_found"})

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_schema(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.code == "dataset_not_found"


def test_schema_rejects_an_empty_identifier() -> None:
    with _client(lambda _request: httpx.Response(200, json=_schema_payload())) as client:
        with pytest.raises(ValueError):
            client.get_schema("")


def test_explorer_reads_are_never_retried() -> None:
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        return httpx.Response(503, json={"error": "dataset_storage_error"})

    with _client(handler) as client:
        with pytest.raises(FrontendError):
            client.get_preview(DATASET_ID)

    assert calls == [f"/datasets/{DATASET_ID}/preview"]
