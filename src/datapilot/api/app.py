"""FastAPI application factory."""

import asyncio
from contextlib import asynccontextmanager
import logging
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from datapilot import __version__
from datapilot.analysis.engine import AnalysisEngine
from datapilot.api.health import router as health_router
from datapilot.api.middleware import RequestBodyLimitMiddleware
from datapilot.api.routes.analysis import router as analysis_router
from datapilot.api.routes.datasets import router as datasets_router
from datapilot.core.errors import DataPilotError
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

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            await _cleanup_in_thread(dataset_store)
        except Exception:
            logger.error("Initial dataset session cleanup failed; startup aborted.")
            raise RuntimeError("Initial dataset session cleanup failed.") from None
        cleanup_task = asyncio.create_task(
            _cleanup_sessions_periodically(
                dataset_store,
                current.dataset_cleanup_interval_seconds,
            )
        )
        try:
            yield
        finally:
            cleanup_task.cancel()
            try:
                await cleanup_task
            except asyncio.CancelledError:
                pass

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
    app.include_router(analysis_router)
    return app


app = create_app()
