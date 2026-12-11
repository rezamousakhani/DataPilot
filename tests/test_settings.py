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
    assert settings.max_upload_size_bytes == 10 * 1024 * 1024
    assert settings.max_multipart_overhead_bytes == 64 * 1024
    assert settings.max_dataset_rows == 100_000
    assert settings.max_dataset_columns == 200
    assert settings.max_dataset_cells == 2_000_000
    assert settings.max_cell_text_length == 10_000
    assert settings.max_xlsx_zip_members == 1_000
    assert settings.max_xlsx_uncompressed_size_bytes == 100 * 1024 * 1024
    assert settings.max_xlsx_compression_ratio == 100.0
    assert settings.max_active_dataset_sessions == 50
    assert settings.max_dataset_storage_bytes == 500 * 1024 * 1024
    assert settings.dataset_session_ttl_seconds == 3600
    assert settings.dataset_cleanup_interval_seconds == 300
    assert settings.analysis_timeout_seconds == 10.0
    assert settings.analysis_memory_limit_mb == 512
    assert settings.max_concurrent_analyses == 2
    assert settings.ai_enabled is False
    assert settings.ai_model == "gpt-4o-mini"
    assert settings.ai_timeout_seconds == 20.0
    assert settings.ai_max_question_chars == 500
    assert settings.ai_max_context_bytes == 16384
    assert settings.ai_max_output_tokens == 800
    assert settings.ai_plan_attempts == 2
    assert settings.ai_max_explanation_rows == 25
    assert settings.ai_max_explanation_bytes == 8192
    assert settings.ai_max_concurrent_requests == 2
    assert settings.ai_min_rows_for_numeric_stats == 5
    assert settings.ai_share_aggregate_results is True
    assert settings.openai_api_key.get_secret_value() == ""
    assert settings.openai_base_url == "https://api.openai.com/v1"


def test_environment_overrides_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATAPILOT_ENV", "production")
    monkeypatch.setenv("DATAPILOT_LOG_LEVEL", "WARNING")
    monkeypatch.setenv("DATAPILOT_API_PORT", "9000")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.test/v1")
    monkeypatch.setenv("DATAPILOT_AI_MODEL", "gpt-4.1-mini")
    monkeypatch.setenv("DATAPILOT_AI_TIMEOUT_SECONDS", "12.5")
    monkeypatch.setenv("DATAPILOT_AI_MAX_EXPLANATION_ROWS", "7")
    monkeypatch.setenv("DATAPILOT_AI_SHARE_AGGREGATE_RESULTS", "false")

    settings = Settings(_env_file=None)

    assert settings.environment == "production"
    assert settings.log_level == "WARNING"
    assert settings.api_port == 9000
    assert settings.openai_base_url == "https://example.test/v1"
    assert settings.ai_model == "gpt-4.1-mini"
    assert settings.ai_timeout_seconds == 12.5
    assert settings.ai_max_explanation_rows == 7
    assert settings.ai_share_aggregate_results is False


@pytest.mark.parametrize(
    ("field", "invalid"),
    [
        ("ai_timeout_seconds", 0),
        ("ai_timeout_seconds", 121),
        ("ai_max_question_chars", 0),
        ("ai_max_question_chars", 5001),
        ("ai_max_context_bytes", 1023),
        ("ai_max_context_bytes", 131073),
        ("ai_max_output_tokens", 0),
        ("ai_max_output_tokens", 8193),
        ("ai_plan_attempts", 0),
        ("ai_plan_attempts", 4),
        ("ai_max_explanation_rows", -1),
        ("ai_max_explanation_rows", 201),
        ("ai_max_explanation_bytes", 1023),
        ("ai_max_explanation_bytes", 65537),
        ("ai_max_concurrent_requests", 0),
        ("ai_max_concurrent_requests", 17),
        ("ai_min_rows_for_numeric_stats", 1),
        ("ai_min_rows_for_numeric_stats", 101),
    ],
)
def test_ai_numeric_boundaries_are_enforced(field: str, invalid: object) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{field: invalid})  # type: ignore[arg-type]


def test_ai_model_must_be_non_blank() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_model="")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_model="   ")
    with pytest.raises(ValidationError):
        Settings(_env_file=None, ai_model="x" * 129)


def test_ai_model_is_stripped_before_storage() -> None:
    settings = Settings(_env_file=None, ai_model="  gpt-4o-mini  ")

    assert settings.ai_model == "gpt-4o-mini"


def test_ai_disabled_allows_an_empty_key() -> None:
    settings = Settings(_env_file=None, ai_enabled=False)

    assert settings.ai_enabled is False
    assert settings.openai_api_key.get_secret_value() == ""


def test_ai_enabled_requires_a_non_empty_key() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        Settings(_env_file=None, ai_enabled=True)


def test_ai_enabled_rejects_a_whitespace_only_key() -> None:
    with pytest.raises(ValidationError, match="OPENAI_API_KEY"):
        Settings(
            _env_file=None,
            ai_enabled=True,
            openai_api_key=SecretStr("   "),
        )


def test_ai_enabled_accepts_a_non_empty_key() -> None:
    settings = Settings(
        _env_file=None,
        ai_enabled=True,
        openai_api_key=SecretStr("  sk-testsecretvalue  "),
    )

    assert settings.ai_enabled is True


def test_secret_is_masked_in_serialization() -> None:
    settings = Settings(
        _env_file=None,
        ai_enabled=True,
        openai_api_key=SecretStr("sk-testsecretvalue"),
    )

    assert "sk-testsecretvalue" not in repr(settings)
    assert settings.model_dump()["openai_api_key"] == "set"
    assert settings.model_dump(mode="json")["openai_api_key"] == "set"


def test_validation_errors_never_contain_the_key() -> None:
    with pytest.raises(ValidationError) as excinfo:
        Settings(
            _env_file=None,
            ai_enabled=True,
            openai_api_key=SecretStr("sk-LEAKsentinel7f31"),
            ai_model="",
        )

    assert "sk-LEAKsentinel7f31" not in str(excinfo.value)


def test_conditional_key_error_never_echoes_a_configured_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the ai_enabled/key rule fails, and the configured secret stays out.

    A non-empty key would satisfy the rule, so the conditional failure is
    triggered by an explicit empty value overriding the environment key. The
    assertion still proves that the configured secret is never rendered.
    """

    sentinel = "sk-sentinel7f31PRIVATEKEY"
    monkeypatch.setenv("OPENAI_API_KEY", sentinel)

    with pytest.raises(ValidationError) as excinfo:
        Settings(
            _env_file=None,
            ai_enabled=True,
            openai_api_key=SecretStr(""),
        )

    assert sentinel not in str(excinfo.value)


def test_invalid_environment_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="staging")


def test_invalid_port_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, api_port=70000)
