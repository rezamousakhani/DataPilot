"""Runtime settings loaded from the environment and an optional .env file."""

import tempfile
from pathlib import Path
from typing import Literal

from pydantic import (
    Field,
    SecretStr,
    field_serializer,
    field_validator,
    model_validator,
)
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
EnvironmentName = Literal["local", "test", "production"]


class Settings(BaseSettings):
    """Process settings. Secret values stay masked in serialization and logs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    app_name: str = "DataPilot"
    environment: EnvironmentName = Field(default="local", validation_alias="DATAPILOT_ENV")
    log_level: LogLevel = Field(default="INFO", validation_alias="DATAPILOT_LOG_LEVEL")
    api_host: str = Field(default="127.0.0.1", validation_alias="DATAPILOT_API_HOST")
    api_port: int = Field(
        default=8000,
        ge=1,
        le=65535,
        validation_alias="DATAPILOT_API_PORT",
    )
    max_upload_size_bytes: int = Field(
        default=10 * 1024 * 1024,
        gt=0,
        validation_alias="DATAPILOT_MAX_UPLOAD_SIZE_BYTES",
    )
    max_multipart_overhead_bytes: int = Field(
        default=64 * 1024,
        gt=0,
        validation_alias="DATAPILOT_MAX_MULTIPART_OVERHEAD_BYTES",
    )
    max_dataset_rows: int = Field(
        default=100_000,
        gt=0,
        validation_alias="DATAPILOT_MAX_DATASET_ROWS",
    )
    max_dataset_columns: int = Field(
        default=200,
        gt=0,
        validation_alias="DATAPILOT_MAX_DATASET_COLUMNS",
    )
    max_dataset_cells: int = Field(
        default=2_000_000,
        gt=0,
        validation_alias="DATAPILOT_MAX_DATASET_CELLS",
    )
    max_cell_text_length: int = Field(
        default=10_000,
        gt=0,
        validation_alias="DATAPILOT_MAX_CELL_TEXT_LENGTH",
    )
    max_xlsx_zip_members: int = Field(
        default=1_000,
        gt=0,
        validation_alias="DATAPILOT_MAX_XLSX_ZIP_MEMBERS",
    )
    max_xlsx_uncompressed_size_bytes: int = Field(
        default=100 * 1024 * 1024,
        gt=0,
        validation_alias="DATAPILOT_MAX_XLSX_UNCOMPRESSED_SIZE_BYTES",
    )
    max_xlsx_compression_ratio: float = Field(
        default=100.0,
        gt=1,
        validation_alias="DATAPILOT_MAX_XLSX_COMPRESSION_RATIO",
    )
    max_active_dataset_sessions: int = Field(
        default=50,
        gt=0,
        validation_alias="DATAPILOT_MAX_ACTIVE_DATASET_SESSIONS",
    )
    max_dataset_storage_bytes: int = Field(
        default=500 * 1024 * 1024,
        gt=0,
        validation_alias="DATAPILOT_MAX_DATASET_STORAGE_BYTES",
    )
    dataset_session_ttl_seconds: int = Field(
        default=3600,
        gt=0,
        validation_alias="DATAPILOT_DATASET_SESSION_TTL_SECONDS",
    )
    dataset_storage_dir: Path = Field(
        default_factory=lambda: Path(tempfile.gettempdir()) / "datapilot-sessions",
        validation_alias="DATAPILOT_DATASET_STORAGE_DIR",
    )
    dataset_cleanup_interval_seconds: int = Field(
        default=300,
        gt=0,
        validation_alias="DATAPILOT_DATASET_CLEANUP_INTERVAL_SECONDS",
    )
    analysis_timeout_seconds: float = Field(
        default=10.0,
        gt=0,
        le=120,
        validation_alias="DATAPILOT_ANALYSIS_TIMEOUT_SECONDS",
    )
    analysis_memory_limit_mb: int = Field(
        default=512,
        gt=0,
        le=8192,
        validation_alias="DATAPILOT_ANALYSIS_MEMORY_LIMIT_MB",
    )
    max_concurrent_analyses: int = Field(
        default=2,
        ge=1,
        le=32,
        validation_alias="DATAPILOT_MAX_CONCURRENT_ANALYSES",
    )
    ai_enabled: bool = Field(
        default=False,
        validation_alias="DATAPILOT_AI_ENABLED",
    )
    ai_model: str = Field(
        default="gpt-4o-mini",
        min_length=1,
        max_length=128,
        validation_alias="DATAPILOT_AI_MODEL",
    )
    ai_timeout_seconds: float = Field(
        default=20.0,
        gt=0,
        le=120,
        validation_alias="DATAPILOT_AI_TIMEOUT_SECONDS",
    )
    ai_max_question_chars: int = Field(
        default=500,
        ge=1,
        le=5000,
        validation_alias="DATAPILOT_AI_MAX_QUESTION_CHARS",
    )
    ai_max_context_bytes: int = Field(
        default=16384,
        ge=1024,
        le=131072,
        validation_alias="DATAPILOT_AI_MAX_CONTEXT_BYTES",
    )
    ai_max_output_tokens: int = Field(
        default=800,
        ge=1,
        le=8192,
        validation_alias="DATAPILOT_AI_MAX_OUTPUT_TOKENS",
    )
    ai_plan_attempts: int = Field(
        default=2,
        ge=1,
        le=3,
        validation_alias="DATAPILOT_AI_PLAN_ATTEMPTS",
    )
    ai_max_explanation_rows: int = Field(
        default=25,
        ge=0,
        le=200,
        validation_alias="DATAPILOT_AI_MAX_EXPLANATION_ROWS",
    )
    ai_max_explanation_bytes: int = Field(
        default=8192,
        ge=1024,
        le=65536,
        validation_alias="DATAPILOT_AI_MAX_EXPLANATION_BYTES",
    )
    ai_max_concurrent_requests: int = Field(
        default=2,
        ge=1,
        le=16,
        validation_alias="DATAPILOT_AI_MAX_CONCURRENT_REQUESTS",
    )
    ai_min_rows_for_numeric_stats: int = Field(
        default=5,
        ge=2,
        le=100,
        validation_alias="DATAPILOT_AI_MIN_ROWS_FOR_NUMERIC_STATS",
    )
    ai_share_aggregate_results: bool = Field(
        default=True,
        validation_alias="DATAPILOT_AI_SHARE_AGGREGATE_RESULTS",
    )
    ai_context_ttl_seconds: int = Field(
        default=1800,
        ge=1,
        le=86400,
        validation_alias="DATAPILOT_AI_CONTEXT_TTL_SECONDS",
    )
    ai_context_max_turns: int = Field(
        default=6,
        ge=1,
        le=20,
        validation_alias="DATAPILOT_AI_CONTEXT_MAX_TURNS",
    )
    ai_context_max_bytes: int = Field(
        default=8192,
        ge=64,
        le=65536,
        validation_alias="DATAPILOT_AI_CONTEXT_MAX_BYTES",
    )
    ai_context_max_message_chars: int = Field(
        default=500,
        ge=32,
        le=4000,
        validation_alias="DATAPILOT_AI_CONTEXT_MAX_MESSAGE_CHARS",
    )
    ai_context_max_conversations: int = Field(
        default=50,
        ge=1,
        le=1000,
        validation_alias="DATAPILOT_AI_CONTEXT_MAX_CONVERSATIONS",
    )
    ai_insight_narrative_bytes: int = Field(
        default=8192,
        ge=1024,
        le=65536,
        validation_alias="DATAPILOT_AI_INSIGHT_NARRATIVE_BYTES",
    )
    insights_max_insights: int = Field(
        default=20,
        ge=1,
        le=100,
        validation_alias="DATAPILOT_INSIGHTS_MAX_INSIGHTS",
    )
    insights_max_columns: int = Field(
        default=50,
        ge=1,
        le=200,
        validation_alias="DATAPILOT_INSIGHTS_MAX_COLUMNS",
    )
    insights_max_correlation_columns: int = Field(
        default=15,
        ge=2,
        le=50,
        validation_alias="DATAPILOT_INSIGHTS_MAX_CORRELATION_COLUMNS",
    )
    openai_api_key: SecretStr = Field(
        default_factory=lambda: SecretStr(""),
        validation_alias="OPENAI_API_KEY",
    )
    openai_base_url: str = Field(
        default="https://api.openai.com/v1",
        validation_alias="OPENAI_BASE_URL",
    )

    @field_serializer("openai_api_key", when_used="always")
    def _mask_openai_api_key(self, value: SecretStr) -> str:
        return "set" if value.get_secret_value() else "unset"

    @field_validator("ai_model")
    @classmethod
    def _require_non_blank_model(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("ai_model must not be blank")
        return stripped

    @model_validator(mode="after")
    def _require_key_when_ai_enabled(self) -> "Settings":
        if self.ai_enabled and not self.openai_api_key.get_secret_value().strip():
            raise ValueError("ai_enabled requires OPENAI_API_KEY to be set")
        return self


def get_settings() -> Settings:
    """Load settings from the process environment and a local .env file when present."""

    return Settings()
