"""Application errors that can be shown to clients without internal details."""


class DataPilotError(Exception):
    """Base error for expected application failures."""

    code = "datapilot_error"
    status_code = 400

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message

    def to_client_payload(self) -> dict[str, str]:
        return {"error": self.code, "message": self.message}


class ConfigurationError(DataPilotError):
    """Raised when application settings are missing or invalid."""

    code = "configuration_error"


class DatasetError(DataPilotError):
    """Base error for expected dataset failures."""


class UnsupportedDatasetError(DatasetError):
    """Raised when the upload format is not supported."""

    code = "unsupported_dataset"
    status_code = 415


class InvalidDatasetError(DatasetError):
    """Raised when a dataset is empty or malformed."""

    code = "invalid_dataset"


class UploadTooLargeError(DatasetError):
    """Raised when an upload exceeds the configured limit."""

    code = "upload_too_large"
    status_code = 413


class DatasetCapacityError(DatasetError):
    """Raised when the configured temporary session capacity is exhausted."""

    code = "dataset_capacity_reached"
    status_code = 503


class InvalidSessionIdError(DatasetError):
    """Raised when a session identifier is not in the expected format."""

    code = "invalid_session_id"


class DatasetNotFoundError(DatasetError):
    """Raised when a dataset session does not exist or has expired."""

    code = "dataset_not_found"
    status_code = 404


class DatasetStorageError(DatasetError):
    """Raised when an internal dataset operation cannot be completed."""

    code = "dataset_storage_error"
    status_code = 500


class DatasetExportTooLargeError(DatasetError):
    """Raised when a requested export exceeds the configured size limit."""

    code = "dataset_export_too_large"
    status_code = 413


class AnalysisError(DataPilotError):
    """Base error for expected analysis failures."""


class InvalidAnalysisPlanError(AnalysisError):
    """Raised when an analysis plan is unsupported or inconsistent with data."""

    code = "invalid_analysis_plan"


class AnalysisExecutionError(AnalysisError):
    """Raised when a validated analysis query cannot be executed."""

    code = "analysis_execution_failed"
    status_code = 500


class AnalysisTimeoutError(AnalysisError):
    """Raised when an analysis query exceeds the configured time budget."""

    code = "analysis_timeout"
    status_code = 504


class AnalysisCapacityError(AnalysisError):
    """Raised when the configured number of concurrent analyses is in use."""

    code = "analysis_capacity_reached"
    status_code = 503


class PreparationError(DataPilotError):
    """Base error for expected data-preparation failures."""


class InvalidPreparationPlanError(PreparationError):
    """Raised when a preparation plan is unsupported or inconsistent with data."""

    code = "invalid_preparation_plan"


class PreparationConflictError(PreparationError):
    """Raised when an operation identifier cannot be reused for this request."""

    code = "preparation_conflict"
    status_code = 409



class ReportGenerationError(DataPilotError):
    """Raised when a report cannot be composed or rendered safely."""

    code = "report_generation_failed"
    status_code = 500

class AIError(DataPilotError):
    """Base error for expected AI-layer failures."""


class AIDisabledError(AIError):
    """Raised when the AI layer is not enabled for this deployment."""

    code = "ai_disabled"
    status_code = 503


class AICapacityError(AIError):
    """Raised when the configured number of concurrent AI requests is in use."""

    code = "ai_capacity_reached"
    status_code = 503


class AIProviderError(AIError):
    """Raised when the configured model provider fails or refuses a request."""

    code = "ai_provider_error"
    status_code = 502


class AITimeoutError(AIError):
    """Raised when a model provider call exceeds its configured timeout."""

    code = "ai_timeout"
    status_code = 504


class AIResponseError(AIError):
    """Raised when a model response cannot be parsed into the expected shape."""

    code = "ai_response_invalid"
    status_code = 502


class AIUnusablePlanError(AIError):
    """Raised when a generated plan cannot be validated against the dataset."""

    code = "ai_plan_unusable"
    status_code = 422


class AIRequestError(AIError):
    """Raised when an AI request input is invalid."""

    code = "ai_request_invalid"
    status_code = 422


class AIPlanningError(AIError):
    """Raised when expected internal planning preparation fails."""

    code = "ai_planning_error"
    status_code = 500
