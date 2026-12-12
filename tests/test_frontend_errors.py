"""Frontend error mapping: safe messages, preserved codes."""

from __future__ import annotations

import pytest

from frontend.errors import (
    ErrorKind,
    FrontendError,
    describe_api_error,
    describe_error,
    safe_error_code,
)


def test_every_kind_has_a_distinct_safe_message() -> None:
    messages = {kind: FrontendError(kind).user_message for kind in ErrorKind}

    assert len(set(messages.values())) == len(ErrorKind)
    for message in messages.values():
        assert message
        assert "Traceback" not in message


def test_http_failure_preserves_status_and_machine_code() -> None:
    error = FrontendError(
        ErrorKind.HTTP,
        status_code=404,
        code="dataset_not_found",
        detail="internal detail",
    )

    assert error.status_code == 404
    assert error.code == "dataset_not_found"
    assert error.detail == "internal detail"
    assert "dataset_not_found" not in error.user_message
    assert "internal detail" not in str(error)


def test_configuration_failure_does_not_echo_the_configured_value() -> None:
    error = FrontendError(
        ErrorKind.CONFIGURATION,
        detail="base url must not contain credentials",
    )

    assert "credentials" not in error.user_message
    assert "base url" not in error.user_message


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("dataset_not_found", "dataset_not_found"),
        ("ai_capacity_reached", "ai_capacity_reached"),
        ("a", "a"),
        ("Bad-Code", None),
        ("", None),
        ("x" * 65, None),
        ("error message with spaces", None),
        (None, None),
        (7, None),
        (["code"], None),
    ],
)
def test_only_stable_looking_codes_are_kept(value: object, expected: str | None) -> None:
    assert safe_error_code(value) == expected


def test_describe_error_never_returns_internal_text() -> None:
    assert describe_error(FrontendError(ErrorKind.TIMEOUT)) == (
        "The backend did not respond in time. Try again."
    )
    assert describe_error(RuntimeError("secret internal state")) == (
        "Something went wrong while contacting the backend."
    )
    assert "secret" not in describe_error(RuntimeError("secret internal state"))


def test_frontend_error_is_a_normal_exception() -> None:
    with pytest.raises(FrontendError) as excinfo:
        raise FrontendError(ErrorKind.UNAVAILABLE)

    assert excinfo.value.kind is ErrorKind.UNAVAILABLE


@pytest.mark.parametrize(
    ("code", "fragment"),
    [
        ("unsupported_dataset", ".csv or .xlsx"),
        ("invalid_dataset", "empty or malformed"),
        ("upload_too_large", "larger than the server allows"),
        ("dataset_capacity_reached", "dataset limit"),
        ("dataset_not_found", "no longer available"),
        ("dataset_storage_error", "could not store"),
        ("request_too_large", "larger than the server allows"),
        ("invalid_session_id", "not valid"),
        ("invalid_analysis_plan", "supported analysis"),
        ("analysis_execution_failed", "could not be completed"),
        ("analysis_timeout", "too long"),
        ("analysis_capacity_reached", "as many analyses"),
        ("configuration_error", "not configured correctly"),
    ],
)
def test_known_backend_codes_have_specific_messages(code: str, fragment: str) -> None:
    message = describe_api_error(
        FrontendError(ErrorKind.HTTP, status_code=400, code=code)
    )

    assert fragment in message
    assert code not in message


def test_unknown_or_absent_codes_fall_back_to_the_kind_message() -> None:
    unknown = FrontendError(ErrorKind.HTTP, status_code=418, code="teapot")
    no_code = FrontendError(ErrorKind.HTTP, status_code=500)

    assert describe_api_error(unknown) == unknown.user_message
    assert describe_api_error(no_code) == no_code.user_message
