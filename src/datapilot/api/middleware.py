"""Streaming request-body limits for uploads and JSON endpoints.

The limiter runs at the ASGI layer so oversized bodies are rejected while they
are being received, before any handler buffers them into memory.

Two independent checks are applied:

1. A declared ``Content-Length`` larger than the limit is rejected immediately.
   Malformed or negative values are ignored here and fall through to check 2,
   because the byte counter is the authoritative control.
2. Every received ``http.request`` chunk is counted. Exceeding the limit raises
   ``_RequestBodyTooLarge`` inside the application's receive path.

Once a request is known to be oversized the middleware owns the response: it
rewrites whatever the application started into a single HTTP 413 response. It
must never emit a second ``http.response.start``, because that is an ASGI
protocol violation and clients would see a truncated or duplicated response.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from fastapi.responses import JSONResponse
from starlette.formparsers import MultiPartException

_UPLOAD_ERROR: dict[str, str] = {
    "error": "upload_too_large",
    "message": "The uploaded file exceeds the configured size limit.",
}
_UPLOAD_ERROR_BODY = (
    b'{"error":"upload_too_large",'
    b'"message":"The uploaded file exceeds the configured size limit."}'
)

_REQUEST_ERROR: dict[str, str] = {
    "error": "request_too_large",
    "message": "The request body exceeds the configured size limit.",
}
_REQUEST_ERROR_BODY = (
    b'{"error":"request_too_large",'
    b'"message":"The request body exceeds the configured size limit."}'
)

_UPLOAD_PATH = "/datasets"


def _normalize_path(path: str) -> str:
    """Collapse trailing slashes so ``/datasets/`` matches ``/datasets``."""

    stripped = path.rstrip("/")
    return stripped or "/"


def _error_payload_for(path: str) -> tuple[dict[str, str], bytes]:
    """Return the client payload appropriate for the request path."""

    if _normalize_path(path) == _UPLOAD_PATH:
        return _UPLOAD_ERROR, _UPLOAD_ERROR_BODY
    return _REQUEST_ERROR, _REQUEST_ERROR_BODY


def _json_headers(body: bytes) -> list[tuple[bytes, bytes]]:
    return [
        (b"content-type", b"application/json"),
        (b"content-length", str(len(body)).encode("ascii")),
    ]


def _replace_start(message: dict[str, Any], body: bytes) -> dict[str, Any]:
    """Rewrite an application response start into a 413 with a known body."""

    headers = [
        (name, value)
        for name, value in message.get("headers", [])
        if name.lower() != b"content-length"
    ]
    if not any(name.lower() == b"content-type" for name, _ in headers):
        headers.append((b"content-type", b"application/json"))
    headers.append((b"content-length", str(len(body)).encode("ascii")))
    return {**message, "status": 413, "headers": headers}


class _RequestBodyTooLarge(MultiPartException):
    """Raised from the receive path once the byte budget is exhausted.

    ``MultiPartException`` is the base class Starlette's multipart parser
    already catches, so an in-flight form parse unwinds cleanly instead of
    surfacing as an unhandled server error.
    """

    def __init__(self) -> None:
        super().__init__("Request body exceeds the configured size limit.")


class RequestBodyLimitMiddleware:
    """Reject HTTP request bodies larger than the configured byte budget."""

    def __init__(
        self,
        app: Callable[..., Awaitable[None]],
        max_request_body_bytes: int,
    ) -> None:
        if max_request_body_bytes <= 0:
            raise ValueError("max_request_body_bytes must be positive")
        self.app = app
        self.max_request_body_bytes = max_request_body_bytes

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        error_payload, error_body = _error_payload_for(scope.get("path", ""))

        if self._declared_length_too_large(scope):
            await self._reject(scope, receive, send, error_payload)
            return

        state: dict[str, bool | int] = {
            "received": 0,
            "too_large": False,
            "started": False,
            "finished": False,
        }

        async def limited_receive() -> dict[str, Any]:
            message = await receive()
            if message["type"] == "http.request":
                received = int(state["received"]) + len(message.get("body", b""))
                state["received"] = received
                if received > self.max_request_body_bytes:
                    state["too_large"] = True
                    raise _RequestBodyTooLarge()
            return message

        async def limited_send(message: dict[str, Any]) -> None:
            kind = message["type"]
            if not state["too_large"]:
                if kind == "http.response.start":
                    state["started"] = True
                elif kind == "http.response.body" and not message.get("more_body", False):
                    state["finished"] = True
                await send(message)
                return

            if kind == "http.response.start":
                state["started"] = True
                await send(_replace_start(message, error_body))
                return

            if kind == "http.response.body":
                if state["finished"]:
                    return
                if not state["started"]:
                    state["started"] = True
                    await send(
                        {
                            "type": "http.response.start",
                            "status": 413,
                            "headers": _json_headers(error_body),
                        }
                    )
                state["finished"] = True
                await send(
                    {
                        "type": "http.response.body",
                        "body": error_body,
                        "more_body": False,
                    }
                )

        try:
            await self.app(scope, limited_receive, limited_send)
        except _RequestBodyTooLarge:
            # The application may have swallowed the exception or may have let
            # it escape. Only start a response when nothing was sent yet, and
            # only complete one that was started but never finished.
            if state["finished"]:
                return
            if state["started"]:
                state["finished"] = True
                await send(
                    {
                        "type": "http.response.body",
                        "body": error_body,
                        "more_body": False,
                    }
                )
                return
            await self._reject(scope, receive, send, error_payload)

    def _declared_length_too_large(self, scope: dict[str, Any]) -> bool:
        for name, value in scope.get("headers", []):
            if name.lower() != b"content-length":
                continue
            try:
                declared = int(value)
            except (TypeError, ValueError):
                # A malformed value is not trusted; streaming enforcement still
                # bounds the body that actually arrives.
                continue
            if declared > self.max_request_body_bytes:
                return True
        return False

    @staticmethod
    async def _reject(
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
        payload: dict[str, str],
    ) -> None:
        response = JSONResponse(status_code=413, content=payload)
        await response(scope, receive, send)
