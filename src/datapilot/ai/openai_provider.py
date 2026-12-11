"""OpenAI-compatible chat-completions provider.

The provider speaks the standard ``POST /chat/completions`` protocol over
``httpx`` and retains only the first choice's message content. It never logs
request content, credentials, headers, or raw upstream bodies, and it maps
every failure to a sanitized application error.
"""

from __future__ import annotations

import time
from typing import Any, Callable
from urllib.parse import urlsplit

import httpx

from datapilot.ai.provider import ProviderResult
from datapilot.core.errors import AIProviderError, AITimeoutError

_MAX_RETRIES = 2
_MAX_BACKOFF_SECONDS = 2.0
_DEFAULT_MAX_RESPONSE_BYTES = 1024 * 1024
_RETRYABLE_STATUSES = frozenset({429})


def _normalize_base_url(base_url: object) -> str:
    """Return a safe absolute http(s) base URL without a trailing slash."""

    if not isinstance(base_url, str):
        raise ValueError("base_url must be an absolute http(s) URL")
    candidate = base_url.strip()
    if not candidate or any(character.isspace() for character in candidate):
        raise ValueError("base_url must be an absolute http(s) URL")
    try:
        parts = urlsplit(candidate)
        port = parts.port
    except ValueError:
        raise ValueError("base_url must be an absolute http(s) URL") from None

    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise ValueError("base_url must be an absolute http(s) URL")
    if parts.username is not None or parts.password is not None:
        raise ValueError("base_url must not contain credentials")
    if parts.query or parts.fragment:
        raise ValueError("base_url must not contain a query or fragment")
    if port is not None and not 0 < port < 65536:
        raise ValueError("base_url must be an absolute http(s) URL")
    return candidate.rstrip("/")


class OpenAICompatibleProvider:
    """One reusable client for an OpenAI-compatible chat-completions endpoint.

    Client ownership follows construction: when ``client`` is omitted the
    provider creates and owns an ``httpx.Client`` (explicit timeout,
    ``follow_redirects=False``) and ``close()`` closes it. A caller-supplied
    client is borrowed, not owned: the provider uses it as-is and ``close()``
    leaves it open, so the caller keeps responsibility for its lifetime,
    timeout, and redirect policy.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 20.0,
        max_retries: int = _MAX_RETRIES,
        backoff_seconds: float = 0.5,
        max_response_bytes: int = _DEFAULT_MAX_RESPONSE_BYTES,
        client: httpx.Client | None = None,
        sleeper: Callable[[float], None] | None = None,
    ) -> None:
        normalized_base_url = _normalize_base_url(base_url)
        if not isinstance(api_key, str) or not api_key.strip():
            raise ValueError("api_key must be a non-blank string")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be a non-blank string")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")
        if not 0 <= max_retries <= _MAX_RETRIES:
            raise ValueError(f"max_retries must be between 0 and {_MAX_RETRIES}")
        if backoff_seconds < 0:
            raise ValueError("backoff_seconds must not be negative")
        if max_response_bytes <= 0:
            raise ValueError("max_response_bytes must be positive")

        self._endpoint = normalized_base_url + "/chat/completions"
        self._api_key = api_key
        self._model = model
        self._max_retries = max_retries
        self._backoff_seconds = backoff_seconds
        self._max_response_bytes = max_response_bytes
        self._sleeper = sleeper or time.sleep
        self._owns_client = client is None
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(timeout_seconds),
            follow_redirects=False,
        )

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(model={self._model!r})"

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_output_tokens: int,
    ) -> ProviderResult:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be positive")

        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": max_output_tokens,
            "temperature": 0,
        }

        attempt = 0
        while True:
            try:
                response = self._request(payload)
            except httpx.TimeoutException:
                raise AITimeoutError(
                    "The model provider request timed out."
                ) from None
            except httpx.NetworkError:
                if attempt >= self._max_retries:
                    raise AIProviderError(
                        "The model provider could not be reached."
                    ) from None
                self._pause(attempt)
                attempt += 1
                continue
            except httpx.HTTPError:
                raise AIProviderError(
                    "The model provider request failed."
                ) from None

            status = response.status_code
            if status in _RETRYABLE_STATUSES or 500 <= status <= 599:
                if attempt >= self._max_retries:
                    raise AIProviderError(
                        f"The model provider returned HTTP {status}."
                    )
                self._pause(attempt)
                attempt += 1
                continue
            if not 200 <= status <= 299:
                raise AIProviderError(
                    f"The model provider returned HTTP {status}."
                )
            return self._parse(response)

    def _request(self, payload: dict[str, Any]) -> httpx.Response:
        """Bound decoded bytes while streaming, and close on every exit path."""

        with self._client.stream(
            "POST", self._endpoint, headers=self._headers(), json=payload
        ) as response:
            status = response.status_code
            # Error and redirect bodies are neither needed nor safe to retain.
            if not 200 <= status <= 299:
                return httpx.Response(status)
            body = bytearray()
            for chunk in response.iter_bytes(chunk_size=8192):
                if len(body) + len(chunk) > self._max_response_bytes:
                    raise AIProviderError("The model provider response was too large.")
                body.extend(chunk)
            # These are already decoded bytes; retaining Content-Encoding would
            # cause a second decompression when constructing the buffered result.
            return httpx.Response(status, content=bytes(body))

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def __enter__(self) -> "OpenAICompatibleProvider":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.close()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def _pause(self, attempt: int) -> None:
        delay = min(self._backoff_seconds * (2**attempt), _MAX_BACKOFF_SECONDS)
        if delay > 0:
            self._sleeper(delay)

    def _parse(self, response: httpx.Response) -> ProviderResult:
        if len(response.content) > self._max_response_bytes:
            raise AIProviderError("The model provider response was too large.")

        try:
            data = response.json()
        except (ValueError, RecursionError):
            raise AIProviderError(
                "The model provider returned an invalid response."
            ) from None

        if not isinstance(data, dict):
            raise AIProviderError(
                "The model provider returned an invalid response."
            )
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise AIProviderError(
                "The model provider returned no choices."
            )
        first = choices[0]
        if not isinstance(first, dict):
            raise AIProviderError(
                "The model provider returned an invalid response."
            )
        message = first.get("message")
        if not isinstance(message, dict):
            raise AIProviderError(
                "The model provider returned no message."
            )
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise AIProviderError(
                "The model provider returned no usable content."
            )

        model = data.get("model")
        return ProviderResult(
            content=content,
            model=model if isinstance(model, str) and model.strip() else self._model,
        )
