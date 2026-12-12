"""Frontend HTTP client: transport, timeouts, and failure mapping."""

from __future__ import annotations

import httpx
import pytest

from frontend.api_client import (
    DEFAULT_BASE_URL,
    ApiClient,
    normalize_base_url,
    resolve_base_url,
)
from frontend.errors import ErrorKind, FrontendError

BASE_URL = "http://backend.test:8000"
SECRET_BODY = "PRIVATE_UPSTREAM_DETAIL"


def _client(handler, **overrides: object) -> ApiClient:
    return ApiClient(
        BASE_URL,
        transport=httpx.MockTransport(handler),
        **overrides,
    )


def _health_handler(payload: object = None, status: int = 200):
    body = payload if payload is not None else {"status": "ok", "service": "datapilot"}

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/health"
        return httpx.Response(status, json=body)

    return handler


def test_valid_health_response() -> None:
    with _client(_health_handler()) as client:
        health = client.health()

    assert health.status == "ok"
    assert health.service == "datapilot"
    assert client.closed is True


def test_connection_failure_is_reported_as_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    assert excinfo.value.kind is ErrorKind.UNAVAILABLE
    assert excinfo.value.status_code is None
    assert "refused" not in excinfo.value.user_message


def test_read_timeout_is_reported_as_timeout() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow", request=request)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    assert excinfo.value.kind is ErrorKind.TIMEOUT


def test_http_error_preserves_status_and_code_without_the_body() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": "dataset_not_found", "message": SECRET_BODY},
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    error = excinfo.value
    assert error.kind is ErrorKind.HTTP
    assert error.status_code == 404
    assert error.code == "dataset_not_found"
    assert SECRET_BODY not in str(error)
    assert SECRET_BODY not in error.user_message


def test_http_error_without_a_json_body_has_no_code() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text=SECRET_BODY)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    assert excinfo.value.status_code == 500
    assert excinfo.value.code is None
    assert SECRET_BODY not in str(excinfo.value)


def test_invalid_json_is_reported_as_invalid_response() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="not json")

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "ok",
        {"status": "ok"},
        {"status": "down", "service": "datapilot"},
        {"status": "ok", "service": ""},
        {"status": "ok", "service": 7},
    ],
)
def test_unexpected_health_structure_is_rejected(payload: object) -> None:
    with _client(_health_handler(payload)) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


@pytest.mark.parametrize(
    "value",
    [
        "",
        "   ",
        "backend.test:8000",
        "ftp://backend.test",
        "http://user:secret@backend.test",
        "http://backend.test/path?token=secret",
        "http://backend.test/path#fragment",
        "http://backend.test:70000",
        "http://backend.test:0",
        "http://back end.test",
    ],
)
def test_invalid_backend_urls_are_rejected(value: str) -> None:
    with pytest.raises(FrontendError) as excinfo:
        normalize_base_url(value)

    assert excinfo.value.kind is ErrorKind.CONFIGURATION
    assert "secret" not in str(excinfo.value)
    assert "token" not in str(excinfo.value)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("http://127.0.0.1:8000", "http://127.0.0.1:8000"),
        ("http://127.0.0.1:8000/", "http://127.0.0.1:8000"),
        (" https://api.example.test/v1/ ", "https://api.example.test/v1"),
        ("HTTP://LOCALHOST:8000", "HTTP://LOCALHOST:8000"),
    ],
)
def test_valid_backend_urls_are_normalized(value: str, expected: str) -> None:
    assert normalize_base_url(value) == expected


def test_default_base_url_is_localhost(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATAPILOT_API_BASE_URL", raising=False)

    assert resolve_base_url() == DEFAULT_BASE_URL


def test_environment_overrides_the_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAPILOT_API_BASE_URL", "https://api.example.test/")

    assert resolve_base_url() == "https://api.example.test"


def test_invalid_environment_configuration_raises_configuration_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATAPILOT_API_BASE_URL", "ftp://api.example.test")

    with pytest.raises(FrontendError) as excinfo:
        ApiClient()

    assert excinfo.value.kind is ErrorKind.CONFIGURATION


def test_invalid_timeout_is_rejected() -> None:
    with pytest.raises(FrontendError) as excinfo:
        ApiClient(BASE_URL, timeout_seconds=0)

    assert excinfo.value.kind is ErrorKind.CONFIGURATION


def test_close_is_idempotent_and_context_manager_closes() -> None:
    client = _client(_health_handler())
    client.close()
    client.close()

    assert client.closed is True

    with _client(_health_handler()) as scoped:
        assert scoped.closed is False
    assert scoped.closed is True


def test_redirects_are_not_followed() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(307, headers={"location": "http://elsewhere.test/"})

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.health()

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 307
