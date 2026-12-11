"""Provider-independent chat completion interface.

The abstraction is deliberately tiny: one method, one immutable result. It has
no knowledge of HTTP, FastAPI, application schemas, analysis, or any vendor
SDK, so the provider can be replaced without touching business logic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class ProviderResult:
    """The safe projection of one provider response.

    Only the message content and optional model metadata are retained. Raw
    responses, headers, request objects, and credentials are never stored.
    """

    content: str
    model: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.content, str) or not self.content.strip():
            raise ValueError("provider content must be a non-blank string")
        if self.model is not None and (
            not isinstance(self.model, str) or not self.model.strip()
        ):
            raise ValueError("provider model must be a non-blank string when provided")


@runtime_checkable
class ChatProvider(Protocol):
    """Minimal interface every model provider must implement."""

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_output_tokens: int,
    ) -> ProviderResult:
        """Return one completion for the supplied system and user messages."""
        ...
