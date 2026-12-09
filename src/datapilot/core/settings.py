"""Runtime settings loaded from the environment and an optional .env file."""

import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_serializer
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


def get_settings() -> Settings:
    """Load settings from the process environment and a local .env file when present."""

    return Settings()
