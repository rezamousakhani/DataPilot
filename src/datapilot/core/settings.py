"""Runtime settings loaded from the environment and an optional .env file."""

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
