"""Structured logs redact credentials."""

import io
import json
import logging

from datapilot.core.logging import configure_logging, redact
from datapilot.core.settings import Settings


def test_redact_masks_common_secret_shapes() -> None:
    text = redact(
        "Authorization: Bearer abc.def-123 OPENAI_API_KEY=supersecret token sk-testsecretvalue"
    )

    assert "abc.def-123" not in text
    assert "supersecret" not in text
    assert "sk-testsecretvalue" not in text
    assert text.count("[REDACTED]") == 3


def test_logger_emits_redacted_json() -> None:
    configure_logging(Settings(_env_file=None, log_level="INFO"))
    buffer = io.StringIO()
    logger = logging.getLogger("datapilot")
    logger.handlers[0].setStream(buffer)

    logger.info("calling provider with OPENAI_API_KEY=%s", "supersecret")

    payload = json.loads(buffer.getvalue())
    assert payload["level"] == "INFO"
    assert payload["logger"] == "datapilot"
    assert "supersecret" not in payload["message"]
    assert "[REDACTED]" in payload["message"]
    assert "timestamp" in payload
