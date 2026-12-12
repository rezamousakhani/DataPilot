"""Dataset endpoints on the frontend client: upload and delete."""

from __future__ import annotations

import httpx
import pytest

from frontend.api_client import ApiClient, DatasetMetadata
from frontend.errors import ErrorKind, FrontendError

BASE_URL = "http://backend.test:8000"
DATASET_ID = "a" * 32
CSV = b"region,amount\nnorth,10.5\nsouth,5.0\n"


def _payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "filename": "sales.csv",
        "file_type": "csv",
        "row_count": 2,
        "column_count": 2,
        "columns": [
            {"name": "region", "data_type": "string"},
            {"name": "amount", "data_type": "float64"},
        ],
        "created_at": "2026-12-11T17:00:00+00:00",
        "expires_at": "2026-12-11T18:00:00+00:00",
    }
    payload.update(overrides)
    return payload


def _client(handler) -> ApiClient:
    return ApiClient(BASE_URL, transport=httpx.MockTransport(handler))


def test_upload_sends_one_multipart_file_and_parses_metadata() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["content_type"] = request.headers.get("content-type", "")
        captured["body"] = request.content
        return httpx.Response(201, json=_payload())

    with _client(handler) as client:
        metadata = client.upload_dataset("sales.csv", CSV)

    assert captured["method"] == "POST"
    assert captured["path"] == "/datasets"
    assert str(captured["content_type"]).startswith("multipart/form-data")
    body = captured["body"]
    assert isinstance(body, bytes)
    assert b'name="file"' in body
    assert b'filename="sales.csv"' in body
    assert CSV in body

    assert isinstance(metadata, DatasetMetadata)
    assert metadata.dataset_id == DATASET_ID
    assert metadata.filename == "sales.csv"
    assert metadata.file_type == "csv"
    assert metadata.row_count == 2
    assert metadata.column_count == 2
    assert [(column.name, column.data_type) for column in metadata.columns] == [
        ("region", "string"),
        ("amount", "float64"),
    ]
    assert metadata.expires_at == "2026-12-11T18:00:00+00:00"


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (415, "unsupported_dataset"),
        (400, "invalid_dataset"),
        (413, "upload_too_large"),
        (503, "dataset_capacity_reached"),
    ],
)
def test_upload_maps_each_expected_failure(status: int, code: str) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": code, "message": "internal"})

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.upload_dataset("sales.csv", CSV)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == status
    assert excinfo.value.code == code
    assert "internal" not in str(excinfo.value)


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "not an object",
        _payload(dataset_id=""),
        _payload(filename=7),
        _payload(row_count=True),
        _payload(row_count=-1),
        _payload(column_count="2"),
        _payload(columns="region"),
        _payload(columns=[{"name": "region"}]),
        _payload(columns=[{"name": "region", "data_type": 1}]),
        _payload(created_at=None),
        _payload(expires_at=""),
    ],
)
def test_malformed_upload_responses_are_rejected(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(201, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.upload_dataset("sales.csv", CSV)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_upload_transport_failures_are_mapped() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with _client(timeout_handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.upload_dataset("sales.csv", CSV)
    assert excinfo.value.kind is ErrorKind.TIMEOUT

    def refused_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _client(refused_handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.upload_dataset("sales.csv", CSV)
    assert excinfo.value.kind is ErrorKind.UNAVAILABLE


def test_upload_is_never_retried() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(503, json={"error": "dataset_capacity_reached"})

    with _client(handler) as client:
        with pytest.raises(FrontendError):
            client.upload_dataset("sales.csv", CSV)

    assert calls == [1]


def test_delete_calls_the_dataset_path_and_accepts_no_content() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(204)

    with _client(handler) as client:
        client.delete_dataset(DATASET_ID)

    assert captured == {"method": "DELETE", "path": f"/datasets/{DATASET_ID}"}


def test_delete_quotes_the_dataset_id() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw_path"] = request.url.raw_path.decode()
        return httpx.Response(204)

    with _client(handler) as client:
        client.delete_dataset("a/b")

    assert captured["raw_path"] == "/datasets/a%2Fb"


def test_delete_failure_preserves_status_and_code() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "dataset_not_found"})

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.delete_dataset(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 404
    assert excinfo.value.code == "dataset_not_found"


def test_delete_rejects_an_empty_identifier() -> None:
    with _client(lambda _request: httpx.Response(204)) as client:
        with pytest.raises(ValueError):
            client.delete_dataset("")


def test_upload_rejects_an_empty_filename_or_non_bytes() -> None:
    with _client(lambda _request: httpx.Response(201, json=_payload())) as client:
        with pytest.raises(ValueError):
            client.upload_dataset("", CSV)
        with pytest.raises(ValueError):
            client.upload_dataset("sales.csv", "not bytes")  # type: ignore[arg-type]
