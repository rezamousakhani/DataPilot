"""Isolate tests from developer environment variables."""

import pytest

_ENV_NAMES = (
    "DATAPILOT_ENV",
    "DATAPILOT_LOG_LEVEL",
    "DATAPILOT_API_HOST",
    "DATAPILOT_API_PORT",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
)


@pytest.fixture(autouse=True)
def clear_settings_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in _ENV_NAMES:
        monkeypatch.delenv(name, raising=False)
