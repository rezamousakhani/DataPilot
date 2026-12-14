"""End-to-end: the real preparation API behind the real frontend client.

This proves the payloads ``frontend.prepare`` builds are actually accepted by the
backend, rather than restating the schema. The app, the storage, the plan
validator, and the execution engine are the production code path; only the
transport is in-process.
"""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import datapilot.api.app as app_module
from datapilot.core.settings import Settings
from frontend import prepare
from frontend.api_client import ApiClient

CSV = b"region,note,score\n north ,a,1\nsouth,b,2\n north ,a,1\nsouth,c,3\n"


@pytest.fixture()
def prepared(tmp_path: Path):
    """Yield (client, dataset_id) wired to a real app over in-process transport."""

    settings = Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    app = app_module.create_app(settings)

    with TestClient(app) as transport_client:

        def handler(request: httpx.Request) -> httpx.Response:
            upstream = transport_client.request(
                request.method,
                request.url.path,
                content=request.content,
                headers={"content-type": request.headers.get("content-type", "")},
                params=dict(request.url.params),
            )
            return httpx.Response(upstream.status_code, content=upstream.content)

        client = ApiClient("http://backend.test", transport=httpx.MockTransport(handler))
        uploaded = client.upload_dataset("sales.csv", CSV)
        yield client, uploaded.dataset_id
        client.close()


def _plan() -> dict:
    """A plan built entirely through the frontend builders."""

    return prepare.build_plan(
        [
            prepare.build_operation("trim_text", columns=["region"]),
            prepare.build_operation("drop_duplicates"),
            prepare.build_operation("drop_columns", columns=["note"]),
        ]
    )


def test_the_built_plan_previews_and_applies_against_the_real_backend(
    prepared,
) -> None:
    client, dataset_id = prepared

    quality = client.get_quality(dataset_id)
    assert quality.row_count == 4
    assert quality.column_count == 3

    plan = _plan()
    preview = client.preview_preparation(dataset_id, plan)

    assert preview.source.row_count == 4
    assert preview.source.column_count == 3
    assert preview.result.row_count == 3
    assert preview.result.column_count == 2
    assert [column.name for column in preview.columns] == ["region", "score"]
    # The trim ran before the duplicate check, so both " north " rows collapse.
    assert [row["region"] for row in preview.rows] == ["north", "south", "south"]
    assert preview.plan_hash

    operation_id = prepare.new_operation_id()
    created = client.apply_preparation(dataset_id, operation_id, plan)

    assert created.created is True
    assert created.parent_dataset_id == dataset_id
    assert created.plan_hash == preview.plan_hash
    assert created.result.row_count == 3
    assert created.result.column_count == 2

    # The stored version loads through the ordinary dataset endpoint.
    stored = client.get_dataset_metadata(created.dataset_id)
    assert stored.row_count == 3
    assert [column.name for column in stored.columns] == ["region", "score"]

    # The source is untouched.
    original = client.get_preview(dataset_id, limit=10)
    assert original.returned_rows == 4
    assert original.columns == ("region", "note", "score")


def test_replaying_the_same_apply_returns_the_same_version(prepared) -> None:
    client, dataset_id = prepared
    plan = _plan()
    operation_id = prepare.new_operation_id()

    first = client.apply_preparation(dataset_id, operation_id, plan)
    second = client.apply_preparation(dataset_id, operation_id, plan)

    assert first.created is True
    assert second.created is False
    assert second.dataset_id == first.dataset_id


def test_the_version_chain_lists_both_versions(prepared) -> None:
    client, dataset_id = prepared
    created = client.apply_preparation(
        dataset_id, prepare.new_operation_id(), _plan()
    )

    versions = client.get_versions(created.dataset_id)

    assert versions.complete is True
    assert [version.dataset_id for version in versions.versions] == [
        dataset_id,
        created.dataset_id,
    ]
    assert versions.source is not None
    assert versions.source.dataset_id == dataset_id
    assert versions.versions[-1].plan_hash == created.plan_hash


def test_an_unsupported_comparison_is_rejected_by_the_backend(prepared) -> None:
    """The frontend offers only valid operators; the backend still decides."""

    client, dataset_id = prepared
    plan = prepare.build_plan(
        [prepare.build_operation("filter_rows", column="region", operator="gt", value=1)]
    )

    with pytest.raises(Exception) as raised:
        client.preview_preparation(dataset_id, plan)

    assert getattr(raised.value, "code", None) == "invalid_preparation_plan"
