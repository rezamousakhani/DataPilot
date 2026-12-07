"""Settings load from explicit values and keep secrets masked."""

import pytest
from pydantic import SecretStr, ValidationError

from datapilot.core.settings import Settings


def test_defaults_load_without_credentials() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_name == "DataPilot"
    assert settings.environment == "local"
    assert settings.log_level == "INFO"
    assert settings.api_host == "127.0.0.1"
    assert settings.api_port == 8000
    assert settings.openai_api_key.get_secret_value() == ""
    assert settings.openai_base_url == "https://api.openai.com/v1"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAPILOT_ENV", "production")
    monkeypatch.setenv("DATAPILOT_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("DATAPILOT_API_PORT", "9000")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")

    settings = Settings(_env_file=None)

    assert settings.environment == "production"
    assert settings.log_level == "WARNING"
    assert settings.api_port == 9000
    assert settings.openai_base_url == "https://example.test/v1"


def test_secret_is_masked_in_serialization() -> None:
    settings = Settings(_env_file=None, openai_api_key=SecretStr("sk-testsecretvalue"))

    assert "sk-testsecretvalue" not in repr(settings)
    assert settings.model_dump()["openai_api_key"] == "set"
    assert settings.model_dump(mode="json")["openai_api_key"] == "set"


def test_invalid_environment_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="staging")


def test_invalid_port_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=70000)
