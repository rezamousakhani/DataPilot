"""ASGI request-body limit behavior, including protocol edge cases."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from typing import Any

import pytest
from starlette.formparsers import MultiPartException

from datapilot.api.middleware import RequestBodyLimitMiddleware

Message = dict[str, Any]


def _run(
    app: Callable[..., Awaitable[None]],
    *,
    path: str = "/datasets",
    headers: list[tuple[bytes, bytes]] | None = None,
    chunks: list[bytes] | None = None,
    max_bytes: int = 8,
) -> list[Message]:
    """Drive the middleware with a scripted ASGI receive/send pair."""

    body_chunks = chunks if chunks is not None else [b"1234", b"5678", b"90"]
    sent: list[Message] = []
    index = 0

    async def receive() -> Message:
        nonlocal index
        if index >= len(body_chunks):
            return {"type": "http.disconnect"}
        body = body_chunks[index]
        index += 1
        return {
            "type": "http.request",
            "body": body,
            "more_body": index < len(body_chunks),
        }

    async def send(message: Message) -> None:
        sent.append(message)

    middleware = RequestBodyLimitMiddleware(app, max_request_body_bytes=max_bytes)
    asyncio.run(
        middleware(
            {
                "type": "http",
                "method": "POST",
                "path": path,
                "headers": headers or [],
            },
            receive,
            send,
        )
    )
    return sent


def _starts(messages: list[Message]) -> list[Message]:
    return [message for message in messages if message["type"] == "http.response.start"]


def _bodies(messages: list[Message]) -> list[Message]:
    return [message for message in messages if message["type"] == "http.response.body"]


async def _drain_app(scope, receive, send) -> None:
    """Read the whole body and never respond; the limiter must respond."""

    while True:
        message = await receive()
        if message["type"] == "http.request" and not message.get("more_body"):
            return


async def _swallowing_app(scope, receive, send) -> None:
    """Mimic Starlette's form parser: catch the signal, respond, re-raise."""

    try:
        while True:
            message = await receive()
            if message["type"] == "http.request" and not message.get("more_body"):
                break
    except MultiPartException:
        await send(
            {
                "type": "http.response.start",
                "status": 400,
                "headers": [(b"content-type", b"application/json")],
            }
        )
        await send(
            {
                "type": "http.response.body",
                "body": b'{"detail":"parse failed"}',
                "more_body": False,
            }
        )
        raise


async def _late_limit_app(scope, receive, send) -> None:
    """Start responding before consuming the body, then trip the limit."""

    await receive()
    await send(
        {
            "type": "http.response.start",
            "status": 200,
            "headers": [(b"content-length", b"100")],
        }
    )
    await send({"type": "http.response.body", "body": b"first", "more_body": True})
    while True:
        message = await receive()
        if message["type"] == "http.request" and not message.get("more_body"):
            return


async def _silent_app(scope, receive, send) -> None:
    message = await receive()
    if message["type"] == "http.disconnect":
        return


def test_declared_content_length_over_limit_is_rejected_before_reading() -> None:
    sent = _run(
        _drain_app,
        headers=[(b"content-length", b"9999")],
        chunks=[b"ignored"],
    )

    assert _starts(sent)[0]["status"] == 413
    assert _bodies(sent)[0]["body"] == (
        b'{"error":"upload_too_large",'
        b'"message":"The uploaded file exceeds the configured size limit."}'
    )


def test_trailing_slash_dataset_path_still_uses_upload_payload() -> None:
    sent = _run(
        _drain_app,
        path="/datasets/",
        headers=[(b"content-length", b"9999")],
        chunks=[b"ignored"],
    )

    assert _starts(sent)[0]["status"] == 413
    assert b"upload_too_large" in _bodies(sent)[0]["body"]


def test_non_dataset_path_uses_generic_request_code() -> None:
    sent = _run(
        _drain_app,
        path="/analysis",
        headers=[(b"content-length", b"9999")],
        chunks=[b"ignored"],
    )

    assert _starts(sent)[0]["status"] == 413
    assert b"request_too_large" in _bodies(sent)[0]["body"]


def test_chunked_body_over_limit_is_rejected_once() -> None:
    sent = _run(_drain_app)

    assert len(_starts(sent)) == 1
    assert _starts(sent)[0]["status"] == 413
    assert len(_bodies(sent)) == 1


def test_application_response_is_rewritten_without_second_start() -> None:
    sent = _run(_swallowing_app)

    starts = _starts(sent)
    assert len(starts) == 1, "a second http.response.start violates ASGI"
    assert starts[0]["status"] == 413
    headers = dict(starts[0]["headers"])
    assert headers[b"content-type"] == b"application/json"
    assert int(headers[b"content-length"]) == len(_bodies(sent)[0]["body"])

    bodies = _bodies(sent)
    assert len(bodies) == 1
    assert b"upload_too_large" in bodies[0]["body"]
    assert bodies[0]["more_body"] is False


def test_response_already_started_is_completed_not_restarted() -> None:
    """Once a response start is on the wire the status cannot change.

    The invariant that still must hold is that the middleware never emits a
    second ``http.response.start`` and always finishes the body exactly once.
    """

    sent = _run(_late_limit_app)

    starts = _starts(sent)
    assert len(starts) == 1, "a second http.response.start violates ASGI"
    assert starts[0]["status"] == 200

    bodies = _bodies(sent)
    assert bodies[-1]["body"] == (
        b'{"error":"upload_too_large",'
        b'"message":"The uploaded file exceeds the configured size limit."}'
    )
    assert bodies[-1]["more_body"] is False


def test_malformed_content_length_falls_back_to_streaming_enforcement() -> None:
    sent = _run(
        _drain_app,
        headers=[(b"content-length", b"not-a-number")],
    )

    assert _starts(sent)[0]["status"] == 413


def test_negative_content_length_is_not_trusted() -> None:
    sent = _run(
        _drain_app,
        headers=[(b"content-length", b"-1")],
    )

    assert _starts(sent)[0]["status"] == 413


def test_duplicate_content_length_rejects_when_any_exceeds() -> None:
    sent = _run(
        _drain_app,
        headers=[
            (b"content-length", b"4"),
            (b"content-length", b"9999"),
        ],
    )

    assert _starts(sent)[0]["status"] == 413


def test_body_within_limit_is_passed_through_untouched() -> None:
    async def app(scope, receive, send) -> None:
        total = 0
        while True:
            message = await receive()
            total += len(message.get("body", b""))
            if message["type"] == "http.request" and not message.get("more_body"):
                break
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send(
            {
                "type": "http.response.body",
                "body": str(total).encode("ascii"),
                "more_body": False,
            }
        )

    sent = _run(app, chunks=[b"1234", b"5678"])

    assert _starts(sent)[0]["status"] == 200
    assert _bodies(sent)[0]["body"] == b"8"


def test_client_disconnect_before_body_is_not_answered() -> None:
    sent = _run(_silent_app, chunks=[])

    assert sent == []


def test_non_http_scope_is_passed_through() -> None:
    seen: list[str] = []

    async def app(scope, receive, send) -> None:
        seen.append(scope["type"])

    middleware = RequestBodyLimitMiddleware(app, max_request_body_bytes=8)

    async def receive() -> Message:
        return {"type": "lifespan.startup"}

    async def send(_message: Message) -> None:
        return None

    asyncio.run(middleware({"type": "lifespan"}, receive, send))
    assert seen == ["lifespan"]


def test_non_positive_limit_is_rejected_at_construction() -> None:
    async def app(scope, receive, send) -> None:
        return None

    with pytest.raises(ValueError):
        RequestBodyLimitMiddleware(app, max_request_body_bytes=0)
