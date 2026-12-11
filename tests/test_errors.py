"""Application errors expose a stable client payload."""

import pytest

from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
    AIError,
    AIPlanningError,
    AIProviderError,
    AIRequestError,
    AIResponseError,
    AITimeoutError,
    AIUnusablePlanError,
    AnalysisTimeoutError,
    ConfigurationError,
    DataPilotError,
    InvalidAnalysisPlanError,
)


def test_configuration_error_uses_its_own_code() -> None:
    error = ConfigurationError("Log level is invalid.")

    assert isinstance(error, DataPilotError)
    assert error.to_client_payload() == {
        "error": "configuration_error",
        "message": "Log level is invalid.",
    }


@pytest.mark.parametrize(
    ("error_class", "code", "status_code"),
    [
        (AIDisabledError, "ai_disabled", 503),
        (AICapacityError, "ai_capacity_reached", 503),
        (AIProviderError, "ai_provider_error", 502),
        (AITimeoutError, "ai_timeout", 504),
        (AIResponseError, "ai_response_invalid", 502),
        (AIUnusablePlanError, "ai_plan_unusable", 422),
        (AIRequestError, "ai_request_invalid", 422),
        (AIPlanningError, "ai_planning_error", 500),
    ],
)
def test_ai_errors_expose_code_status_and_payload(
    error_class: type[AIError],
    code: str,
    status_code: int,
) -> None:
    error = error_class("Safe message.")

    assert isinstance(error, AIError)
    assert isinstance(error, DataPilotError)
    assert error.code == code
    assert error.status_code == status_code
    assert error.to_client_payload() == {
        "error": code,
        "message": "Safe message.",
    }


@pytest.mark.parametrize(
    ("error_class", "code", "status_code"),
    [
        (ConfigurationError, "configuration_error", 400),
        (InvalidAnalysisPlanError, "invalid_analysis_plan", 400),
        (AnalysisTimeoutError, "analysis_timeout", 504),
    ],
)
def test_existing_error_codes_and_statuses_are_unchanged(
    error_class: type[DataPilotError],
    code: str,
    status_code: int,
) -> None:
    error = error_class("Existing message.")

    assert error.code == code
    assert error.status_code == status_code
    assert error.to_client_payload() == {
        "error": code,
        "message": "Existing message.",
    }
