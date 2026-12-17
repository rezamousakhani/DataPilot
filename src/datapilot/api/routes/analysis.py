"""Deterministic analysis endpoint.

The endpoint accepts a declarative :class:`~datapilot.analysis.plan.AnalysisPlan`,
never SQL or Python. Malformed plan shapes are rejected by Pydantic (HTTP 422);
plans that reference unknown columns or misuse a column kind are rejected with
``invalid_analysis_plan`` (HTTP 400).
"""

import asyncio

from fastapi import APIRouter, Request

from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.pipeline import AnalysisPipeline, validate_pipeline
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import AnalysisPipelineResult, AnalysisResult
from datapilot.analysis.validation import validate_plan
from datapilot.core.errors import InvalidAnalysisPlanError
from datapilot.data.profiling import describe_columns
from datapilot.data.session_store import DatasetSessionStore
from datapilot.schemas.assistant import AnalysisPlanValidation

router = APIRouter(prefix="/datasets", tags=["analysis"])


def _store(request: Request) -> DatasetSessionStore:
    return request.app.state.dataset_store


def _engine(request: Request) -> AnalysisEngine:
    return request.app.state.analysis_engine


@router.post(
    "/{dataset_id}/analysis/validate",
    response_model=AnalysisPlanValidation,
)
async def validate_dataset_plan(
    request: Request,
    dataset_id: str,
    plan: AnalysisPlan,
) -> AnalysisPlanValidation:
    """Validate one plan against a stored dataset without executing it."""

    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    try:
        validate_plan(plan, describe_columns(frame))
    except InvalidAnalysisPlanError as error:
        return AnalysisPlanValidation(
            dataset_id=dataset_id,
            valid=False,
            reason=error.message,
        )
    return AnalysisPlanValidation(dataset_id=dataset_id, valid=True)


@router.post(
    "/{dataset_id}/analysis/pipeline/validate",
    response_model=AnalysisPlanValidation,
)
async def validate_dataset_pipeline(
    request: Request,
    dataset_id: str,
    pipeline: AnalysisPipeline,
) -> AnalysisPlanValidation:
    """Validate one bounded pipeline against a stored dataset without executing."""

    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    try:
        validate_pipeline(pipeline, describe_columns(frame))
    except InvalidAnalysisPlanError as error:
        return AnalysisPlanValidation(
            dataset_id=dataset_id,
            valid=False,
            reason=error.message,
        )
    return AnalysisPlanValidation(dataset_id=dataset_id, valid=True)


@router.post(
    "/{dataset_id}/analysis/pipeline",
    response_model=AnalysisPipelineResult,
)
async def analyze_pipeline(
    request: Request,
    dataset_id: str,
    pipeline: AnalysisPipeline,
) -> AnalysisPipelineResult:
    """Run one validated bounded pipeline against a stored dataset snapshot."""

    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    return await asyncio.to_thread(
        _engine(request).execute_pipeline,
        dataset_id,
        frame,
        pipeline,
    )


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
