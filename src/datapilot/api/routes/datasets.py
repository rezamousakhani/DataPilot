"""Dataset upload and temporary-session endpoints."""

import asyncio
from typing import Annotated

from fastapi import APIRouter, File, Query, Request, Response, UploadFile, status

from datapilot.data.ingestion import json_safe_value
from datapilot.data.profiling import describe_columns, profile_dataset
from datapilot.data.session_store import DatasetMetadata, DatasetSessionStore
from datapilot.schemas.datasets import (
    ColumnMetadata,
    ColumnSchema,
    DatasetMetadataResponse,
    DatasetPreviewResponse,
    DatasetProfileResponse,
    DatasetSchemaResponse,
)

router = APIRouter(prefix="/datasets", tags=["datasets"])


def _store(request: Request) -> DatasetSessionStore:
    return request.app.state.dataset_store


def _metadata_response(metadata: DatasetMetadata) -> DatasetMetadataResponse:
    """Map stored session metadata onto the public response contract.

    Stored metadata records the raw Pandas dtype as ``dtype``; the public
    schema exposes it as ``data_type``. The mapping is explicit so the two
    representations can evolve independently without silently dropping fields.
    """

    return DatasetMetadataResponse(
        dataset_id=metadata.dataset_id,
        filename=metadata.filename,
        file_type=metadata.file_type,
        row_count=metadata.row_count,
        column_count=metadata.column_count,
        columns=[
            ColumnMetadata(name=column.name, data_type=column.dtype)
            for column in metadata.columns
        ],
        created_at=metadata.created_at,
        expires_at=metadata.expires_at,
    )


@router.post(
    "",
    response_model=DatasetMetadataResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_dataset(
    request: Request,
    file: Annotated[UploadFile, File()],
) -> DatasetMetadataResponse:
    try:
        metadata = await asyncio.to_thread(
            _store(request).create_dataset,
            file.filename or "",
            file.file,
        )
        return _metadata_response(metadata)
    finally:
        await file.close()


@router.get(
    "/{dataset_id}",
    response_model=DatasetMetadataResponse,
)
def get_dataset_metadata(request: Request, dataset_id: str) -> DatasetMetadataResponse:
    return _metadata_response(_store(request).get_metadata(dataset_id))


@router.get(
    "/{dataset_id}/preview",
    response_model=DatasetPreviewResponse,
)
def get_dataset_preview(
    request: Request,
    dataset_id: str,
    limit: Annotated[int, Query(ge=1, le=100)] = 20,
) -> DatasetPreviewResponse:
    frame = _store(request).load_dataset(dataset_id)
    rows = [
        {
            str(column): json_safe_value(value)
            for column, value in row.items()
        }
        for row in frame.head(limit).to_dict(orient="records")
    ]
    return DatasetPreviewResponse(
        dataset_id=dataset_id,
        columns=[str(column) for column in frame.columns],
        rows=rows,
        returned_rows=len(rows),
    )


@router.get(
    "/{dataset_id}/profile",
    response_model=DatasetProfileResponse,
)
def get_dataset_profile(request: Request, dataset_id: str) -> DatasetProfileResponse:
    frame = _store(request).load_dataset(dataset_id)
    profile = profile_dataset(frame)
    return DatasetProfileResponse(dataset_id=dataset_id, **profile)


@router.get(
    "/{dataset_id}/schema",
    response_model=DatasetSchemaResponse,
)
def get_dataset_schema(request: Request, dataset_id: str) -> DatasetSchemaResponse:
    """Return the column allowlist used to validate analysis plans."""

    frame = _store(request).load_dataset(dataset_id)
    return DatasetSchemaResponse(
        dataset_id=dataset_id,
        row_count=int(len(frame.index)),
        columns=[
            ColumnSchema(name=column.name, kind=column.kind)
            for column in describe_columns(frame)
        ],
    )


@router.delete(
    "/{dataset_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_dataset(request: Request, dataset_id: str) -> Response:
    _store(request).delete_dataset(dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)
