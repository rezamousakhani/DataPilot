"""Application errors expose a stable client payload."""

from datapilot.core.errors import ConfigurationError, DataPilotError


def test_configuration_error_uses_its_own_code() -> None:
    error = ConfigurationError("Log level is invalid.")

    assert isinstance(error, DataPilotError)
    assert error.to_client_payload() == {
        "error": "configuration_error",
        "message": "Log level is invalid.",
    }
