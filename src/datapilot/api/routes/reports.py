"""PDF report generation endpoint.

The route orchestrates the existing :class:`ReportComposer` and
:class:`ReportRenderer`; it contains no report logic and stores no files.
"""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import quote

from fastapi import APIRouter, Request, Response

from datapilot.core.errors import DataPilotError, ReportGenerationError
from datapilot.data.session_store import DatasetSessionStore
from datapilot.reports import ReportComposer, ReportRenderer
from datapilot.reports.renderer import ReportRenderError
from datapilot.schemas.reports import ReportRequest

router = APIRouter(prefix="/datasets", tags=["reports"])
logger = logging.getLogger("datapilot.api.reports")


def _content_disposition(filename: str) -> str:
    """ASCII-safe Content-Disposition with a UTF-8 fallback name."""

    stem, _dot, extension = filename.rpartition(".")
    ascii_stem = "".join(
        character
        if 32 <= ord(character) < 127 and character not in '"\\'
        else "_"
        for character in stem
    ).strip(" ._") or "report"
    ascii_name = f"{ascii_stem}.{extension}" if extension else ascii_stem
    return (
        f'attachment; filename="{ascii_name}"; '
        f"filename*=UTF-8''{quote(filename, safe='')}"
    )


def _composer(request: Request) -> ReportComposer:
    composer = getattr(request.app.state, "report_composer", None)
    if composer is None:
        raise ReportGenerationError("Report composition is unavailable.")
    return composer


def _renderer(request: Request) -> ReportRenderer:
    renderer = getattr(request.app.state, "report_renderer", None)
    if renderer is None:
        raise ReportGenerationError("Report rendering is unavailable.")
    return renderer


@router.post("/{dataset_id}/reports/pdf")
async def generate_report_pdf(
    request: Request,
    dataset_id: str,
    body: ReportRequest,
) -> Response:
    """Compose and render one bounded PDF report for a stored dataset."""

    store: DatasetSessionStore = request.app.state.dataset_store
    composer = _composer(request)
    renderer = _renderer(request)

    try:
        report = await asyncio.to_thread(
            composer.compose,
            store,
            dataset_id,
            body,
        )
        rendered = await asyncio.to_thread(renderer.render, report)
    except DataPilotError:
        raise
    except (ReportRenderError, ValueError):
        # Composition and rendering failures are expected bounded conditions;
        # never expose their message, path, or traceback to the client.
        raise ReportGenerationError(
            "The report could not be generated from this dataset."
        ) from None
    except Exception:
        logger.warning("Unexpected report generation failure.")
        raise ReportGenerationError(
            "The report could not be generated from this dataset."
        ) from None

    headers = {
        "Content-Disposition": _content_disposition(rendered.filename),
        "Content-Length": str(rendered.content_length),
        "Cache-Control": "no-store",
        "X-Content-Type-Options": "nosniff",
        "X-Report-Pages": str(rendered.page_count),
        "X-Report-Sections": ",".join(rendered.sections_rendered),
    }
    return Response(
        content=rendered.pdf_bytes,
        media_type=rendered.content_type,
        headers=headers,
    )
