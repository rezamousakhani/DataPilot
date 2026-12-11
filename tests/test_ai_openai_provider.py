"""OpenAI-compatible provider behaviour, with no real network calls."""

from __future__ import annotations

import json

import httpx
import pytest

from datapilot.ai.openai_provider import OpenAICompatibleProvider
from datapilot.core.errors import AIProviderError, AITimeoutError

BASE_URL = "https://provider.test/v1"
API_KEY = "sk-test-sentinel-7f31"
MODEL = "gpt-test"


def _client(handler) -> httpx.Client:
    return httpx.Client(
        transport=httpx.MockTransport(handler),
        follow_redirects=False,
    )


def _provider(handler, *, client: httpx.Client | None = None, **overrides):
    return OpenAICompatibleProvider(
        base_url=BASE_URL,
        api_key=API_KEY,
        model=MODEL,
        timeout_seconds=5.0,
        sleeper=lambda _seconds: None,
        client=client or _client(handler),
        **overrides,
    )


def _success_handler(content: str = "answer", model: str = MODEL):
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": model,
                "choices": [{"message": {"role": "assistant", "content": content}}],
            },
        )

    return handler


def test_request_shape_and_successful_extraction() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["authorization"] = request.headers.get("authorization")
        captured["content_type"] = request.headers.get("content-type")
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "model": MODEL,
                "choices": [
                    {"message": {"role": "assistant", "content": "verified"}}
                ],
            },
        )

    with _provider(handler) as provider:
        result = provider.complete(
            system="system prompt",
            user="user question",
            max_output_tokens=123,
        )

    assert captured["url"] == f"{BASE_URL}/chat/completions"
    assert captured["authorization"] == f"Bearer {API_KEY}"
    assert captured["content_type"] == "application/json"
    body = captured["body"]
    assert body["model"] == MODEL
    assert body["max_tokens"] == 123
    assert body["temperature"] == 0
    assert body["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user question"},
    ]
    assert result.content == "verified"
    assert result.model == MODEL


def test_provider_falls_back_to_configured_model_when_absent() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "answer"}}]},
        )

    result = _provider(handler).complete(
        system="s", user="u", max_output_tokens=10
    )

    assert result.model == MODEL


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"choices": []},
        {"choices": "not-a-list"},
        {"choices": [{}]},
        {"choices": [{"message": {}}]},
        {"choices": [{"message": {"content": None}}]},
        {"choices": [{"message": {"content": 123}}]},
        {"choices": [{"message": {"content": "   "}}]},
        {"choices": ["not-a-dict"]},
    ],
)
def test_malformed_response_structures_are_rejected(payload: object) -> None:
    provider = _provider(lambda _request: httpx.Response(200, json=payload))

    with pytest.raises(AIProviderError):
        provider.complete(system="s", user="u", max_output_tokens=10)


def test_invalid_json_is_rejected() -> None:
    provider = _provider(
        lambda _request: httpx.Response(
            200, content=b"not-json", headers={"content-type": "application/json"}
        )
    )

    with pytest.raises(AIProviderError):
        provider.complete(system="s", user="u", max_output_tokens=10)


@pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 422])
def test_client_errors_are_not_retried(status: int) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": "nope"})

    with pytest.raises(AIProviderError, match=f"HTTP {status}"):
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert calls == 1


def test_429_is_retried_then_succeeds() -> None:
    calls = 0
    success = _success_handler("after-retry")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(429, json={"error": "rate limited"})
        return success(request)

    result = _provider(handler).complete(
        system="s", user="u", max_output_tokens=10
    )

    assert calls == 2
    assert result.content == "after-retry"


def test_server_error_is_retried_then_succeeds() -> None:
    calls = 0
    success = _success_handler("recovered")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "temporarily unavailable"})
        return success(request)

    result = _provider(handler).complete(
        system="s", user="u", max_output_tokens=10
    )

    assert calls == 2
    assert result.content == "recovered"


def test_network_error_is_retried_then_succeeds() -> None:
    calls = 0
    success = _success_handler("recovered")

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return success(request)

    result = _provider(handler).complete(
        system="s", user="u", max_output_tokens=10
    )

    assert calls == 2
    assert result.content == "recovered"


@pytest.mark.parametrize("status", [500, 502, 503, 504])
def test_server_errors_are_retried_then_exhausted(status: int) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(status, json={"error": "upstream"})

    with pytest.raises(AIProviderError, match=f"HTTP {status}"):
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert calls == 3  # initial attempt plus two retries


def test_429_is_retried_then_exhausted() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(429, json={"error": "rate limited"})

    with pytest.raises(AIProviderError, match="HTTP 429"):
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert calls == 3


def test_network_failure_is_retried_then_exhausted() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ConnectError("connection refused", request=request)

    with pytest.raises(AIProviderError, match="could not be reached"):
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert calls == 3


def test_timeout_is_not_retried() -> None:
    calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        raise httpx.ReadTimeout("too slow", request=request)

    with pytest.raises(AITimeoutError):
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert calls == 1


def test_api_key_never_appears_in_exception_text() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": f"bad key {API_KEY}"})

    with pytest.raises(AIProviderError) as excinfo:
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert API_KEY not in str(excinfo.value)


def test_upstream_error_body_never_appears_in_exception_text() -> None:
    sentinel = "SECRET-UPSTREAM-BODY-7f31"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, content=sentinel.encode("utf-8"))

    with pytest.raises(AIProviderError) as excinfo:
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert sentinel not in str(excinfo.value)


def test_oversized_response_is_rejected() -> None:
    provider = _provider(_success_handler("x" * 100), max_response_bytes=10)

    with pytest.raises(AIProviderError, match="too large"):
        provider.complete(system="s", user="u", max_output_tokens=10)


def test_redirect_is_not_followed_and_is_rejected() -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(302, headers={"location": "https://evil.test/"})

    with pytest.raises(AIProviderError, match="HTTP 302"):
        _provider(handler).complete(system="s", user="u", max_output_tokens=10)

    assert calls == 1


def test_context_manager_does_not_close_an_injected_client() -> None:
    client = _client(_success_handler())

    with _provider(_success_handler(), client=client) as provider:
        provider.complete(system="s", user="u", max_output_tokens=10)

    assert not client.is_closed


def test_close_does_not_close_an_injected_client() -> None:
    client = _client(_success_handler())
    provider = _provider(_success_handler(), client=client)

    provider.close()

    assert not client.is_closed


def test_close_closes_an_internally_created_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[httpx.Client] = []
    real_client = httpx.Client

    def factory(**kwargs: object) -> httpx.Client:
        client = real_client(
            transport=httpx.MockTransport(_success_handler()),
            follow_redirects=False,
        )
        created.append(client)
        return client

    monkeypatch.setattr(
        "datapilot.ai.openai_provider.httpx.Client", factory
    )
    provider = OpenAICompatibleProvider(
        base_url=BASE_URL,
        api_key=API_KEY,
        model=MODEL,
        timeout_seconds=5.0,
        sleeper=lambda _seconds: None,
    )

    assert created
    assert not created[0].is_closed

    provider.close()

    assert created[0].is_closed


def test_repr_never_exposes_key_endpoint_or_query() -> None:
    base = "https://provider.test/tenant-secret/v1"
    provider = OpenAICompatibleProvider(
        base_url=base,
        api_key=API_KEY,
        model=MODEL,
        sleeper=lambda _seconds: None,
        client=_client(_success_handler()),
    )

    text = repr(provider)

    assert API_KEY not in text
    assert "provider.test" not in text
    assert "tenant-secret" not in text
    assert MODEL in text


@pytest.mark.parametrize(
    ("base_url", "expected"),
    [
        ("https://api.openai.com/v1", "https://api.openai.com/v1"),
        ("https://host.test", "https://host.test"),
        ("http://host.test:8080/openai/v1", "http://host.test:8080/openai/v1"),
        ("  https://host.test/v1/  ", "https://host.test/v1"),
        ("https://host.test/v1//", "https://host.test/v1"),
    ],
)
def test_accepted_base_urls_are_normalized(
    base_url: str, expected: str
) -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "ok"}}]},
        )

    provider = OpenAICompatibleProvider(
        base_url=base_url,
        api_key=API_KEY,
        model=MODEL,
        sleeper=lambda _seconds: None,
        client=_client(handler),
    )
    provider.complete(system="s", user="u", max_output_tokens=10)

    assert captured["url"] == f"{expected}/chat/completions"


@pytest.mark.parametrize(
    "base_url",
    [
        "",
        "   ",
        "api.openai.com/v1",
        "ftp://host.test/v1",
        "https://",
        "https://user:secret@host.test/v1",
        "https://user@host.test/v1",
        "https://host.test/v1?token=secret",
        "https://host.test/v1#fragment",
        "https://host.test:99999/v1",
        "https://host.test/v 1",
    ],
)
def test_unsafe_base_urls_are_rejected(base_url: str) -> None:
    with pytest.raises(ValueError):
        OpenAICompatibleProvider(
            base_url=base_url,
            api_key=API_KEY,
            model=MODEL,
            sleeper=lambda _seconds: None,
            client=_client(_success_handler()),
        )


@pytest.mark.parametrize(
    "overrides",
    [
        {"api_key": ""},
        {"model": "  "},
        {"timeout_seconds": 0},
        {"max_retries": 3},
        {"max_retries": -1},
        {"backoff_seconds": -1},
        {"max_response_bytes": 0},
    ],
)
def test_constructor_rejects_invalid_configuration(overrides: dict[str, object]) -> None:
    kwargs = {
        "base_url": BASE_URL,
        "api_key": API_KEY,
        "model": MODEL,
        "sleeper": lambda _seconds: None,
        "client": _client(_success_handler()),
    }
    kwargs.update(overrides)

    with pytest.raises(ValueError):
        OpenAICompatibleProvider(**kwargs)  # type: ignore[arg-type]


def test_complete_rejects_non_positive_token_limit() -> None:
    provider = _provider(_success_handler())

    with pytest.raises(ValueError):
        provider.complete(system="s", user="u", max_output_tokens=0)


def test_streaming_limit_stops_reading_and_closes_the_response() -> None:
    consumed: list[int] = []
    closed: list[bool] = []

    class EndlessBody(httpx.SyncByteStream):
        def __iter__(self):
            for index in range(100):
                consumed.append(index)
                yield b"x" * 8192

        def close(self):
            closed.append(True)

    provider = _provider(
        lambda _request: httpx.Response(200, stream=EndlessBody()),
        max_response_bytes=8192,
    )
    with pytest.raises(AIProviderError, match="too large"):
        provider.complete(system="s", user="u", max_output_tokens=10)
    assert consumed == [0, 1]
    assert closed == [True]


@pytest.mark.parametrize("status", [429, 503])
def test_zero_retry_policy_makes_exactly_one_upstream_attempt(status) -> None:
    calls: list[httpx.Request] = []

    def handler(request):
        calls.append(request)
        return httpx.Response(status)

    provider = _provider(handler, max_retries=0)
    with pytest.raises(AIProviderError):
        provider.complete(system="s", user="u", max_output_tokens=10)
    assert len(calls) == 1


def test_error_bodies_are_closed_without_being_consumed() -> None:
    closed: list[bool] = []

    class PrivateBody(httpx.SyncByteStream):
        def __iter__(self):
            raise AssertionError("error body must not be read")
            yield b""  # pragma: no cover - makes this a streaming iterator

        def close(self):
            closed.append(True)

    provider = _provider(
        lambda _request: httpx.Response(401, stream=PrivateBody())
    )
    with pytest.raises(AIProviderError, match="HTTP 401"):
        provider.complete(system="s", user="u", max_output_tokens=10)
    assert closed == [True]


def test_gzip_response_is_decoded_once_under_the_decoded_byte_limit() -> None:
    import gzip

    content = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
    provider = _provider(
        lambda _request: httpx.Response(
            200, content=gzip.compress(content),
            headers={"content-encoding": "gzip"},
        ),
        max_response_bytes=len(content),
    )
    assert provider.complete(system="s", user="u", max_output_tokens=10).content == "ok"


def test_stream_read_timeout_is_sanitized_and_closed() -> None:
    closed: list[bool] = []

    class SlowBody(httpx.SyncByteStream):
        def __iter__(self):
            raise httpx.ReadTimeout("PRIVATE_STREAM_DETAIL")
            yield b""  # pragma: no cover

        def close(self):
            closed.append(True)

    provider = _provider(lambda _request: httpx.Response(200, stream=SlowBody()))
    with pytest.raises(AITimeoutError) as failure:
        provider.complete(system="s", user="u", max_output_tokens=10)
    assert "PRIVATE_STREAM_DETAIL" not in str(failure.value)
    assert closed == [True]

