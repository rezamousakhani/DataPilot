"""Application errors that can be shown to clients without internal details."""


class DataPilotError(Exception):
    """Base error for expected application failures."""

    code = "datapilot_error"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def to_client_payload(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


class ConfigurationError(DataPilotError):
    """Raised when application settings are missing or invalid."""

    code = "configuration_error"
