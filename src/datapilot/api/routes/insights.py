"""Automatic insights endpoints.

``GET /datasets/{id}/insights`` runs the deterministic bounded insights engine.
``POST /datasets/{id}/insights/narrative`` recomputes the same verified insights
and asks the optional AI narrative service to explain them; provider failure
degrades to a deterministic fallback narrative, while AI-disabled returns the
standard ``ai_disabled`` error.
"""

import asyncio

from fastapi import APIRouter, Request

from datapilot.ai.insight_narrative import InsightNarrativeService
from datapilot.core.errors import AIDisabledError
from datapilot.data.session_store import DatasetSessionStore
from datapilot.insights import build_dataset_insights
from datapilot.schemas.insights import (
    DatasetInsightsResponse,
    InsightNarrativeResponse,
)

router = APIRouter(prefix="/datasets", tags=["insights"])


def _store(request: Request) -> DatasetSessionStore:
    return request.app.state.dataset_store


def _narrating(request: Request) -> InsightNarrativeService:
    service = getattr(request.app.state, "insight_narrative_service", None)
    if service is None:
        raise AIDisabledError("The AI narrative service is disabled.")
    return service


def _compute(request: Request, dataset_id: str) -> DatasetInsightsResponse:
    frame = _store(request).load_dataset(dataset_id)
    settings = request.app.state.settings
    return build_dataset_insights(
        frame,
        dataset_id=dataset_id,
        max_insights=settings.insights_max_insights,
        max_columns=settings.insights_max_columns,
        max_correlation_columns=settings.insights_max_correlation_columns,
    )


@router.get(
    "/{dataset_id}/insights",
    response_model=DatasetInsightsResponse,
)
def get_dataset_insights(
    request: Request,
    dataset_id: str,
) -> DatasetInsightsResponse:
    """Return deterministic, bounded, evidence-backed insights for a dataset."""

    return _compute(request, dataset_id)


@router.post(
    "/{dataset_id}/insights/narrative",
    response_model=InsightNarrativeResponse,
)
async def generate_dataset_insight_narrative(
    request: Request,
    dataset_id: str,
) -> InsightNarrativeResponse:
    """Explain the verified insights with the optional AI narrative service."""

    service = _narrating(request)
    settings = request.app.state.settings
    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    insights = await asyncio.to_thread(
        build_dataset_insights,
        frame,
        dataset_id=dataset_id,
        max_insights=settings.insights_max_insights,
        max_columns=settings.insights_max_columns,
        max_correlation_columns=settings.insights_max_correlation_columns,
    )
    narrative = await asyncio.to_thread(service.narrate, insights)
    return InsightNarrativeResponse(dataset_id=dataset_id, narrative=narrative)
