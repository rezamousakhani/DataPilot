"""Structured logging with redaction for credentials and tokens."""

import json
import logging
import re
from datetime import UTC, datetime

from datapilot.core.settings import Settings

_BEARER = re.compile(r"(?i)\b(bearer)\s+\S+")
_SECRET_KEY = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")
_ASSIGNMENT = re.compile(
    r"(?i)\b((?:api[_-]?key|openai_api_key|secret|token|password|authorization|credential)"
    r"\s*[=:]\s*)(?!(?:bearer)\b)(\S+)"
)


def redact(text: str) -> str:
    """Replace credential-shaped text with a fixed marker."""

    redacted = _BEARER.sub(r"\1 [REDACTED]", text)
    redacted = _SECRET_KEY.sub("[REDACTED]", redacted)
    redacted = _ASSIGNMENT.sub(r"\1[REDACTED]", redacted)
    return redacted


class RedactingJsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, str] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
        }
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(settings: Settings) -> None:
    """Attach one redacting handler to the DataPilot logger."""

    logger = logging.getLogger("datapilot")
    logger.handlers.clear()
    logger.setLevel(settings.log_level)
    logger.propagate = False
    handler = logging.StreamHandler()
    handler.setFormatter(RedactingJsonFormatter())
    logger.addHandler(handler)
