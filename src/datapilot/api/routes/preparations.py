"""Deterministic preparation preview endpoint.

The endpoint accepts a declarative :class:`~datapilot.preparation.plan.PreparationPlan`,
never SQL or Python. Malformed plan shapes are rejected by Pydantic (HTTP 422);
plans that reference unknown columns, or that would leave the dataset empty, are
rejected with ``invalid_preparation_plan`` (HTTP 400).

Preview is strictly read-only. It loads one snapshot through the store, executes
the plan on the copy ``execute_plan`` makes, and returns a description of the
result. It writes nothing, creates no derived dataset, and leaves the stored
source and the analysis history untouched.
"""

import asyncio
from typing import Annotated

from fastapi import APIRouter, Query, Request, Response

from datapilot.ai.preparation_planning import PreparationPlanningService
from datapilot.core.errors import AIDisabledError, DatasetStorageError
from datapilot.data.ingestion import json_safe_value
from datapilot.data.profiling import describe_columns
from datapilot.data.session_store import DatasetSessionStore, PreparationEffectMetadata
from datapilot.preparation import PreparationPlan, execute_plan, plan_hash
from datapilot.schemas.datasets import ColumnSchema
from datapilot.schemas.preparation_planning import (
    PreparationPlanEnvelope,
    PreparationPlanningRequest,
)
from datapilot.schemas.preparations import (
    DatasetVersion,
    DatasetVersionsResponse,
    PreparationApplyRequest,
    PreparationApplyResponse,
    PreparationEffect,
    PreparationPreviewResponse,
    PreviewDimensions,
    PreviewWarning,
)

router = APIRouter(prefix="/datasets", tags=["preparations"])

#: A preview is a look, not an export: the sample stays small and the caller
#: cannot ask for an unbounded number of rows. The bounds match the existing
#: ``/preview`` endpoint so both behave predictably.
PREVIEW_MIN_LIMIT = 1
PREVIEW_MAX_LIMIT = 100
PREVIEW_DEFAULT_LIMIT = 20


def _store(request: Request) -> DatasetSessionStore:
    return request.app.state.dataset_store


def _planning(request: Request) -> PreparationPlanningService:
    service = getattr(request.app.state, "preparation_planning_service", None)
    if service is None:
        raise AIDisabledError("The AI planning service is disabled.")
    return service


@router.post(
    "/{dataset_id}/preparations/plan",
    response_model=PreparationPlanEnvelope,
)
async def plan_preparation(
    request: Request,
    dataset_id: str,
    body: PreparationPlanningRequest,
) -> PreparationPlanEnvelope:
    """Return one dataset-validated preparation plan or a bounded refusal.

    This endpoint only plans: it never previews, applies, or mutates data.
    """

    service = _planning(request)
    frame = await asyncio.to_thread(_store(request).load_dataset, dataset_id)
    return await asyncio.to_thread(
        service.plan,
        frame,
        body.question,
        current_plan=body.current_plan,
    )


@router.post(
    "/{dataset_id}/preparations/preview",
    response_model=PreparationPreviewResponse,
)
def preview_preparation(
    request: Request,
    dataset_id: str,
    plan: PreparationPlan,
    limit: Annotated[
        int, Query(ge=PREVIEW_MIN_LIMIT, le=PREVIEW_MAX_LIMIT)
    ] = PREVIEW_DEFAULT_LIMIT,
) -> PreparationPreviewResponse:
    """Apply one preparation plan to a snapshot and describe the result."""

    frame = _store(request).load_dataset(dataset_id)

    # ``execute_plan`` validates the plan against this dataset before it copies
    # anything, so an unusable plan fails before any work is done.
    result = execute_plan(frame, plan)
    digest = plan_hash(plan)

    rows = [
        {str(column): json_safe_value(value) for column, value in row.items()}
        for row in result.frame.head(limit).to_dict(orient="records")
    ]
    truncated = len(result.frame.index) > len(rows)

    return PreparationPreviewResponse(
        dataset_id=dataset_id,
        plan_hash=digest,
        source=PreviewDimensions(
            row_count=int(len(frame.index)),
            column_count=int(frame.shape[1]),
        ),
        result=PreviewDimensions(
            row_count=int(len(result.frame.index)),
            column_count=int(result.frame.shape[1]),
        ),
        columns=[
            # ``describe_columns`` is the same allowlist analysis validation
            # uses, so a previewed schema means the same thing as a stored one.
            ColumnSchema(name=column.name, kind=column.kind)
            for column in describe_columns(result.frame)
        ],
        rows=rows,
        returned_rows=len(rows),
        truncated=truncated,
        effects=[
            PreparationEffect(
                kind=effect.kind,
                rows_before=effect.rows_before,
                rows_after=effect.rows_after,
                columns_before=list(effect.columns_before),
                columns_after=list(effect.columns_after),
            )
            for effect in result.effects
        ],
        warnings=(
            [
                PreviewWarning(
                    code="sample_truncated",
                    message=(
                        f"The result has {len(result.frame.index)} rows; "
                        f"only the first {len(rows)} are shown."
                    ),
                )
            ]
            if truncated
            else []
        ),
    )


@router.post(
    "/{dataset_id}/preparations/apply",
    response_model=PreparationApplyResponse,
)
def apply_preparation(
    request: Request,
    response: Response,
    dataset_id: str,
    body: PreparationApplyRequest,
) -> PreparationApplyResponse:
    """Persist one plan as a new immutable dataset version.

    The source is only read: its directory, metadata, and identifier are left
    untouched, and a derived version gets its own id. Repeating the request with
    the same operation identifier and plan returns the original version with
    ``created`` false and status 200 instead of 201.
    """

    store = _store(request)
    frame = store.load_dataset(dataset_id)

    # The same engine and the same validation Preview uses: there is no second
    # transformation path, so a stored version equals what preview showed.
    result = execute_plan(frame, body.plan)
    digest = plan_hash(body.plan)

    metadata, created = store.persist_prepared_dataset(
        dataset_id,
        result.frame,
        operation_id=body.operation_id,
        plan_hash=digest,
        effects=[
            PreparationEffectMetadata(
                kind=effect.kind,
                rows_before=effect.rows_before,
                rows_after=effect.rows_after,
                columns_before=list(effect.columns_before),
                columns_after=list(effect.columns_after),
            )
            for effect in result.effects
        ],
    )

    parent_id = metadata.parent_dataset_id
    if parent_id is None:  # pragma: no cover - a persisted version always has one
        raise DatasetStorageError("The prepared version is missing its lineage.")

    response.status_code = 201 if created else 200
    return PreparationApplyResponse(
        dataset_id=metadata.dataset_id,
        parent_dataset_id=parent_id,
        plan_hash=digest,
        operation_id=body.operation_id,
        created=created,
        source=PreviewDimensions(
            row_count=int(len(frame.index)),
            column_count=int(frame.shape[1]),
        ),
        result=PreviewDimensions(
            row_count=metadata.row_count,
            column_count=metadata.column_count,
        ),
        effects=[
            PreparationEffect(
                kind=effect.kind,
                rows_before=effect.rows_before,
                rows_after=effect.rows_after,
                columns_before=list(effect.columns_before),
                columns_after=list(effect.columns_after),
            )
            for effect in (metadata.preparation_effects or [])
        ],
    )


@router.get(
    "/{dataset_id}/versions",
    response_model=DatasetVersionsResponse,
)
def list_dataset_versions(
    request: Request,
    dataset_id: str,
) -> DatasetVersionsResponse:
    """Return a dataset's version chain, oldest first.

    Reactivating a version is selecting its identifier: every version is a
    standalone dataset that the analysis, profile, quality, and preview
    endpoints already accept, so "undo" is choosing an ancestor id rather than
    reversing an operation. This backend keeps no active-dataset state — that
    selection belongs to the client session — so nothing here is rewritten,
    deleted, or reassigned.
    """

    chain, complete = _store(request).list_versions(dataset_id)
    return DatasetVersionsResponse(
        dataset_id=dataset_id,
        complete=complete,
        versions=[
            DatasetVersion(
                dataset_id=metadata.dataset_id,
                parent_dataset_id=metadata.parent_dataset_id,
                plan_hash=metadata.plan_hash,
                operation_id=metadata.operation_id,
                created_at=metadata.created_at,
                is_source=metadata.parent_dataset_id is None,
            )
            for metadata in chain
        ],
    )
