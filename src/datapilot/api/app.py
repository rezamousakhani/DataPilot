"""FastAPI application factory."""

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from datapilot import __version__
from datapilot.api.health import router as health_router
from datapilot.core.errors import DataPilotError
from datapilot.core.logging import configure_logging
from datapilot.core.settings import Settings, get_settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the API with logging, health, and safe application errors."""

    current = settings if settings is not None else get_settings()
    configure_logging(current)
    app = FastAPI(title=current.app_name, version=__version__)
    app.state.settings = current

    @app.exception_handler(DataPilotError)
    async def handle_datapilot_error(
        _request: Request,
        exc: DataPilotError,
    ) -> JSONResponse:
        return JSONResponse(status_code=400, content=exc.to_client_payload())

    app.include_router(health_router)
    return app


app = create_app()
