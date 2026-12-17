"""AI endpoints: plan a question, or answer it end to end.

Both endpoints keep computation deterministic. ``/plan`` returns a validated
plan and never executes it; ``/ask`` executes only a plan the planning service
validated against the dataset, then explains the computed result. No endpoint
accepts SQL or Python, and no model output is ever executed.
"""

import asyncio

from fastapi import APIRouter, Request

from datapilot.ai.explanation_service import ExplanationService
from datapilot.ai.planning import PlanningService
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.pipeline import AnalysisPipeline
from datapilot.analysis.results import AnalysisResult
from datapilot.core.errors import (
    AIDisabledError,
    AnalysisExecutionError,
    DataPilotError,
)
from datapilot.data.session_store import DatasetSessionStore
from datapilot.schemas.ai import PlanningRequest
from datapilot.schemas.ask import (
    AskAnalysis,
    AskAnswered,
    AskPlan,
    AskRequest,
    AskResponse,
    AskUnsupported,
)
from datapilot.schemas.assistant import PlannedEnvelope, UnsupportedEnvelope

router = APIRouter(prefix="/datasets", tags=["ai"])


def _store(request: Request) -> DatasetSessionStore:
    return request.app.state.dataset_store


def _engine(request: Request) -> AnalysisEngine:
    return request.app.state.analysis_engine


def _planning(request: Request) -> PlanningService:
    service = request.app.state.planning_service
    if service is None:
        raise AIDisabledError("The AI planning service is disabled.")
    return service


def _explaining(request: Request) -> ExplanationService:
    service = request.app.state.explanation_service
    if service is None:
        raise AIDisabledError("The AI explanation service is disabled.")
    return service


@router.post(
    "/{dataset_id}/plan",
    response_model=PlannedEnvelope | UnsupportedEnvelope,
)
async def plan_dataset(
    request: Request,
    dataset_id: str,
    body: PlanningRequest,
) -> PlannedEnvelope | UnsupportedEnvelope:
    """Return one dataset-validated plan or one bounded refusal."""

    service = _planning(request)
    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    return await asyncio.to_thread(service.plan, frame, body.question)


@router.post(
    "/{dataset_id}/ask",
    response_model=AskResponse,
)
async def ask_dataset(
    request: Request,
    dataset_id: str,
    body: AskRequest,
) -> AskAnswered | AskUnsupported:
    """Plan, execute, and explain one question about a stored dataset.

    The plan is executed only after the planning service has validated it
    against the dataset. A refusal short-circuits before any execution.
    """

    planning = _planning(request)
    explaining = _explaining(request)
    engine = _engine(request)

    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    envelope = await asyncio.to_thread(planning.plan, frame, body.question)
    if isinstance(envelope, UnsupportedEnvelope):
        return AskUnsupported(status="unsupported", reason_code=envelope.reason_code)

    try:
        if isinstance(envelope.plan, AnalysisPipeline):
            pipeline_result = await asyncio.to_thread(
                engine.execute_pipeline, dataset_id, frame, envelope.plan
            )
            result: AnalysisResult = pipeline_result.final_analysis_result(
                dataset_id
            )
            final_plan = envelope.plan.steps[-1].plan
            plan_summary = AskPlan.from_pipeline(envelope.plan)
        else:
            result = await asyncio.to_thread(
                engine.execute, dataset_id, frame, envelope.plan
            )
            final_plan = envelope.plan
            plan_summary = AskPlan.from_plan(envelope.plan)
    except DataPilotError:
        raise
    except Exception:
        # Preserve the API error shape without exposing unexpected engine details.
        raise AnalysisExecutionError("The analysis could not be completed.") from None
    explanation = await asyncio.to_thread(
        explaining.explain, body.question, final_plan, result
    )

    return AskAnswered(
        status="answered",
        plan=plan_summary,
        analysis=AskAnalysis.from_result(result),
        explanation=explanation,
    )
