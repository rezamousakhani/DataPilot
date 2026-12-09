"""Deterministic analysis endpoint.

The endpoint accepts a declarative :class:`~datapilot.analysis.plan.AnalysisPlan`,
never SQL or Python. Malformed plan shapes are rejected by Pydantic (HTTP 422);
plans that reference unknown columns or misuse a column kind are rejected with
``invalid_analysis_plan`` (HTTP 400).
"""

import asyncio

from fastapi import APIRouter, Request

from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import AnalysisResult
from datapilot.data.session_store import DatasetSessionStore

router = APIRouter(prefix="/datasets", tags=["analysis"])


def _store(request: Request) -> DatasetSessionStore:
    return request.app.state.dataset_store


def _engine(request: Request) -> AnalysisEngine:
    return request.app.state.analysis_engine


@router.post(
    "/{dataset_id}/analysis",
    response_model=AnalysisResult,
)
async def analyze_dataset(
    request: Request,
    dataset_id: str,
    plan: AnalysisPlan,
) -> AnalysisResult:
    """Run one validated analysis plan against a stored dataset snapshot."""

    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    return await asyncio.to_thread(
        _engine(request).execute,
        dataset_id,
        frame,
        plan,
    )
