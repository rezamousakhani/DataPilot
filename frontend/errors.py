"""User-facing error types for the DataPilot frontend.

Every failure the UI can encounter is reduced to a small set of kinds with a
fixed, safe message. The original exception, HTTP body, and any diagnostic
detail are kept *out* of the message shown to a user: the frontend is a
presentation layer and must not become a way to read backend internals.
"""

from __future__ import annotations

import re
from enum import StrEnum
from typing import Final

#: Backend error codes are lowercase identifiers. Anything else is discarded
#: rather than echoed, so a hostile or unexpected body cannot reach the UI.
_CODE_PATTERN: Final[re.Pattern[str]] = re.compile(r"^[a-z][a-z0-9_]{0,63}$")


class ErrorKind(StrEnum):
    """Why a frontend operation failed, at the granularity the UI needs."""

    CONFIGURATION = "configuration"
    UNAVAILABLE = "unavailable"
    TIMEOUT = "timeout"
    HTTP = "http"
    INVALID_RESPONSE = "invalid_response"


_USER_MESSAGES: Final[dict[ErrorKind, str]] = {
    ErrorKind.CONFIGURATION: (
        "The frontend is not configured correctly. Check the backend URL."
    ),
    ErrorKind.UNAVAILABLE: (
        "The DataPilot backend is not reachable. Start the API and try again."
    ),
    ErrorKind.TIMEOUT: (
        "The backend did not respond in time. Try again."
    ),
    ErrorKind.HTTP: "The backend rejected the request.",
    ErrorKind.INVALID_RESPONSE: (
        "The backend returned a response this frontend cannot read."
    ),
}

#: Messages for the dataset error codes the backend can actually return.
#: Only codes that exist in ``core/errors.py`` are listed.
_CODE_MESSAGES: Final[dict[str, str]] = {
    "unsupported_dataset": (
        "That file type is not supported. Upload a .csv or .xlsx file."
    ),
    "invalid_dataset": (
        "The file could not be read as a dataset. It may be empty or malformed."
    ),
    "upload_too_large": "The file is larger than the server allows.",
    "dataset_capacity_reached": (
        "The server has reached its dataset limit. Delete a dataset or try "
        "again later."
    ),
    "dataset_not_found": (
        "That dataset is no longer available. Upload it again."
    ),
    "dataset_storage_error": (
        "The server could not store the dataset. Try again."
    ),
    "dataset_export_too_large": (
        "This dataset is too large to export in that format."
    ),
    "request_too_large": "The request was larger than the server allows.",
    "invalid_session_id": (
        "That dataset reference is not valid. Upload the file again."
    ),
    # Analysis pipeline codes (``POST /datasets/{id}/ask`` runs the engine).
    "invalid_analysis_plan": (
        "That question could not be turned into a supported analysis of this "
        "dataset. Try asking about a specific column or measure."
    ),
    "analysis_execution_failed": (
        "The analysis could not be completed. Try again, or ask a simpler "
        "question."
    ),
    "analysis_timeout": (
        "The analysis took too long to finish. Try a narrower question."
    ),
    "analysis_capacity_reached": (
        "The server is already running as many analyses as it allows. Try "
        "again in a moment."
    ),
    "configuration_error": (
        "The server is not configured correctly. Contact the operator."
    ),
    # AI pipeline codes (``POST /datasets/{id}/ask``).
    "ai_disabled": (
        "The AI analyst is not enabled on this backend. The Dataset and "
        "Explorer pages still work."
    ),
    "ai_capacity_reached": (
        "The backend is handling too many AI requests right now. Try again "
        "in a moment."
    ),
    "ai_provider_error": (
        "The model provider could not complete the request. Try again."
    ),
    "ai_timeout": (
        "The model provider did not respond in time. Try again."
    ),
    "ai_request_invalid": (
        "That question could not be sent. Check its length and wording."
    ),
    "ai_response_invalid": (
        "The model provider returned a response this backend could not use. "
        "Try rephrasing the question."
    ),
    "ai_plan_unusable": (
        "That question could not be turned into a supported analysis of this "
        "dataset. Try asking about a specific column or measure."
    ),
    "ai_planning_error": (
        "The backend could not prepare the analysis. Try again."
    ),
    # Report generation (``POST /datasets/{id}/reports/pdf``).
    "report_generation_failed": (
        "The report could not be generated. Try again with fewer sections."
    ),
    # Preparation codes (``/preparations/preview`` and ``/preparations/apply``).
    "invalid_preparation_plan": (
        "That preparation step does not fit this dataset. It may use a column "
        "that is gone, compare values the column cannot hold, or remove every "
        "row. Adjust the plan and preview it again."
    ),
    "preparation_conflict": (
        "This apply conflicts with an earlier one. The operation identifier was "
        "already used for a different dataset or plan, or the version it "
        "produced is no longer available. Preview the plan again, then apply it "
        "as a new attempt."
    ),
}


class FrontendError(Exception):
    """A safe, typed frontend failure.

    ``status_code`` and ``code`` are preserved for programmatic handling.
    ``detail`` is internal only: it is never rendered and must not contain
    secrets, request bodies, or dataset content.
    """

    def __init__(
        self,
        kind: ErrorKind,
        *,
        status_code: int | None = None,
        code: str | None = None,
        detail: str | None = None,
    ) -> None:
        super().__init__(_USER_MESSAGES[kind])
        self.kind = kind
        self.status_code = status_code
        self.code = code
        self.detail = detail

    @property
    def user_message(self) -> str:
        """The only text a view may show for this failure."""

        return _USER_MESSAGES[self.kind]


def safe_error_code(value: object) -> str | None:
    """Return a backend error code only when it looks like a stable code."""

    if isinstance(value, str) and _CODE_PATTERN.fullmatch(value):
        return value
    return None


def describe_error(error: BaseException) -> str:
    """Map any exception to a message that is safe to display."""

    if isinstance(error, FrontendError):
        return error.user_message
    return "Something went wrong while contacting the backend."


def describe_api_error(error: FrontendError) -> str:
    """Prefer a code-specific message for a known backend error.

    Unknown codes and non-HTTP failures fall back to the kind's message, so a
    new backend code never produces a blank or internal explanation.
    """

    if error.code is not None:
        message = _CODE_MESSAGES.get(error.code)
        if message is not None:
            return message
    return error.user_message
