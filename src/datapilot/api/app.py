"""FastAPI application factory."""

import asyncio
from contextlib import asynccontextmanager
import logging
import threading
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from datapilot import __version__
from datapilot.ai.conversation import ConversationStore
from datapilot.ai.explanation_service import ExplanationService
from datapilot.ai.insight_narrative import InsightNarrativeService
from datapilot.ai.openai_provider import OpenAICompatibleProvider
from datapilot.ai.planning import PlanningService
from datapilot.ai.preparation_planning import PreparationPlanningService
from datapilot.analysis.engine import AnalysisEngine
from datapilot.api.health import router as health_router
from datapilot.api.middleware import RequestBodyLimitMiddleware
from datapilot.api.routes.ai import router as ai_router
from datapilot.api.routes.analysis import router as analysis_router
from datapilot.api.routes.datasets import router as datasets_router
from datapilot.api.routes.insights import router as insights_router
from datapilot.api.routes.preparations import router as preparations_router
from datapilot.api.routes.reports import router as reports_router
from datapilot.core.errors import DataPilotError
from datapilot.reports import ReportComposer, ReportRenderer
from datapilot.core.logging import configure_logging
from datapilot.core.settings import Settings, get_settings
from datapilot.data.session_store import DatasetSessionStore

logger = logging.getLogger("datapilot.api")

# Request validation errors are client-facing. Only schema-known field names
# are echoed back: arbitrary keys supplied by the caller (including extra
# fields) must never be reflected, so they become "<redacted>".
_SAFE_LOCATION_PARTS = frozenset(
    {
        "body",
        "query",
        "path",
        "header",
        "cookie",
        "operation",
        "column",
        "aggregations",
        "group_by",
        "date_grouping",
        "filters",
        "sort",
        "limit",
        "function",
        "value",
        "operator",
        "granularity",
        "direction",
        "file",
        "dataset_id",
        "steps",
        "id",
        "input",
        "plan",
        "version",
        "second_column",
        "sample",
        "percentile",
    }
)
#: Error codes this project's models can actually emit under Pydantic 2.14.
#: Anything outside this closed set is reported as ``validation_error``.
_ALLOWED_ERROR_TYPES = frozenset(
    {
        # Scalar union branches for Filter.value and primitive fields.
        "bool_type",
        "dict_type",
        "float_type",
        "int_type",
        "list_type",
        "none_required",
        "string_type",
        # Model shape.
        "model_type",
        "missing",
        "extra_forbidden",
        # Literal enums (operations, operators, functions, granularities).
        "literal_error",
        # Numeric bounds and collection/string length constraints.
        "greater_than_equal",
        "less_than_equal",
        "too_short",
        "too_long",
        "string_too_short",
        "string_too_long",
        "string_pattern_mismatch",
        # Model-level validators and malformed JSON bodies.
        "value_error",
        "json_invalid",
        "json_type",
    }
)
_MAX_REPORTED_ISSUES = 20
_MAX_LOCATION_PARTS = 8


def _sanitized_issue(error: dict[str, Any]) -> dict[str, Any]:
    """Reduce one Pydantic error to a safe location and its error type."""

    raw_location = error.get("loc", ())
    if not isinstance(raw_location, (list, tuple)):
        raw_location = ()
    location: list[str | int] = []
    for part in raw_location:
        if isinstance(part, bool):
            location.append("<redacted>")
        elif isinstance(part, int):
            location.append(part)
        elif isinstance(part, str) and part in _SAFE_LOCATION_PARTS:
            location.append(part)
        else:
            location.append("<redacted>")
        if len(location) >= _MAX_LOCATION_PARTS:
            break

    raw_type = error.get("type")
    error_type = (
        raw_type
        if isinstance(raw_type, str) and raw_type in _ALLOWED_ERROR_TYPES
        else "validation_error"
    )
    return {"location": location, "type": error_type}


async def _cleanup_sessions_periodically(
    store: DatasetSessionStore,
    interval_seconds: int,
) -> None:
    while True:
        await asyncio.sleep(interval_seconds)
        try:
            await _cleanup_in_thread(store)
        except Exception:
            logger.error("Expired dataset sessions could not be cleaned up.")


async def _cleanup_in_thread(store: DatasetSessionStore) -> int:
    cleanup_task = asyncio.create_task(asyncio.to_thread(store.cleanup_expired))
    try:
        return await asyncio.shield(cleanup_task)
    except asyncio.CancelledError:
        try:
            await cleanup_task
        except Exception:
            logger.error("Dataset cleanup did not finish cleanly during shutdown.")
        raise


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API with logging, health, dataset routes, and safe errors."""

    current = settings if settings is not None else get_settings()
    configure_logging(current)
    dataset_store = DatasetSessionStore(current)
    analysis_engine = AnalysisEngine(current)
    conversation_store = ConversationStore(current)

    # The provider is created and closed only by the lifespan below. Tests
    # replace ``OpenAICompatibleProvider`` in this module with a fake factory.
    provider: OpenAICompatibleProvider | None = None

    def _close_provider() -> None:
        nonlocal provider
        owned = provider
        provider = None
        if owned is not None:
            try:
                owned.close()
            except Exception:
                logger.error("AI planning provider did not close cleanly.")

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        nonlocal provider
        cleanup_task: asyncio.Task[None] | None = None

        if current.ai_enabled:
            try:
                provider = OpenAICompatibleProvider(
                    base_url=current.openai_base_url,
                    api_key=current.openai_api_key.get_secret_value(),
                    model=current.ai_model,
                    timeout_seconds=current.ai_timeout_seconds,
                    max_retries=0,
                )
                # One process-wide AI budget, not one budget per pipeline stage.
                slots = threading.BoundedSemaphore(current.ai_max_concurrent_requests)
                _app.state.planning_service = PlanningService(
                    current, provider, slots=slots
                )
                _app.state.explanation_service = ExplanationService(
                    current, provider, slots=slots
                )
                _app.state.preparation_planning_service = (
                    PreparationPlanningService(current, provider, slots=slots)
                )
                _app.state.insight_narrative_service = InsightNarrativeService(
                    current, provider, slots=slots
                )
                _app.state.report_composer = ReportComposer(
                    current,
                    analysis_engine,
                    narrative_service=_app.state.insight_narrative_service,
                )
            except Exception:
                _close_provider()
                logger.error("AI planning provider could not be initialized.")
                raise RuntimeError(
                    "AI planning provider could not be initialized."
                ) from None
        else:
            _app.state.planning_service = None
            _app.state.explanation_service = None
            _app.state.preparation_planning_service = None
            _app.state.insight_narrative_service = None
            _app.state.report_composer = ReportComposer(
                current, analysis_engine, narrative_service=None
            )

        try:
            try:
                await _cleanup_in_thread(dataset_store)
            except Exception:
                logger.error("Initial dataset session cleanup failed; startup aborted.")
                raise RuntimeError(
                    "Initial dataset session cleanup failed."
                ) from None
            cleanup_task = asyncio.create_task(
                _cleanup_sessions_periodically(
                    dataset_store,
                    current.dataset_cleanup_interval_seconds,
                )
            )
            yield
        finally:
            try:
                if cleanup_task is not None:
                    cleanup_task.cancel()
                    try:
                        await cleanup_task
                    except asyncio.CancelledError:
                        pass
                    except Exception:
                        logger.error(
                            "Dataset cleanup did not finish cleanly during shutdown."
                        )
            finally:
                _close_provider()

    app = FastAPI(title=current.app_name, version=__version__, lifespan=lifespan)
    app.add_middleware(
        RequestBodyLimitMiddleware,
        max_request_body_bytes=(
            current.max_upload_size_bytes + current.max_multipart_overhead_bytes
        ),
    )
    app.state.settings = current
    app.state.dataset_store = dataset_store
    app.state.analysis_engine = analysis_engine
    app.state.conversation_store = conversation_store
    app.state.planning_service = None
    app.state.explanation_service = None
    app.state.preparation_planning_service = None
    app.state.insight_narrative_service = None
    app.state.report_composer = None
    app.state.report_renderer = ReportRenderer()

    @app.exception_handler(RequestValidationError)
    async def handle_request_validation_error(
        _request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        # exc.errors() may carry "input" and "ctx" with raw request values.
        # Only the sanitized projection below is returned; nothing is logged.
        issues = [
            _sanitized_issue(error)
            for error in exc.errors()[:_MAX_REPORTED_ISSUES]
        ]
        return JSONResponse(
            status_code=422,
            content={
                "error": "request_validation_failed",
                "message": "The request contains invalid fields.",
                "issues": issues,
            },
        )

    @app.exception_handler(DataPilotError)
    async def handle_datapilot_error(
        _request: Request,
        exc: DataPilotError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=exc.to_client_payload(),
        )

    app.include_router(health_router)
    app.include_router(datasets_router)
    app.include_router(preparations_router)
    app.include_router(analysis_router)
    app.include_router(ai_router)
    app.include_router(insights_router)
    app.include_router(reports_router)
    return app


app = create_app()
