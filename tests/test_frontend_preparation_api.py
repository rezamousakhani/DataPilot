"""Preparation, quality, and version endpoints on the frontend client.

Every test drives the real ``ApiClient`` over ``httpx.MockTransport``, so the
request the client builds and the response it parses are both exercised.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from frontend.api_client import (
    ApiClient,
    DatasetVersions,
    PreparationApplyResult,
    PreparationPreview,
    QualityReport,
)
from frontend.errors import ErrorKind, FrontendError, describe_api_error

BASE_URL = "http://backend.test:8000"
DATASET_ID = "a" * 32
DERIVED_ID = "b" * 32
OPERATION_ID = "op-12345678"
PLAN: dict[str, Any] = {"operations": [{"kind": "drop_columns", "columns": ["note"]}]}
PLAN_HASH = "f" * 64


def _client(handler) -> ApiClient:
    return ApiClient(BASE_URL, transport=httpx.MockTransport(handler))


def _quality_payload(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "row_count": 4,
        "column_count": 2,
        "missing": {
            "total_cells": 8,
            "missing_cells": 1,
            "missing_percentage": 12.5,
            "columns_with_missing": 1,
            "complete_columns": 1,
        },
        "duplicates": {"duplicate_rows": 1, "duplicate_percentage": 25.0},
        "columns": [
            {
                "name": "region",
                "data_type": "string",
                "missing_count": 0,
                "missing_percentage": 0.0,
                "numeric_statistics": None,
                "categorical_statistics": {
                    "unique_count": 2,
                    "most_frequent_values": [{"value": "north", "count": 3}],
                },
                "outlier_summary": None,
            },
            {
                "name": "score",
                "data_type": "integer",
                "missing_count": 1,
                "missing_percentage": 25.0,
                "numeric_statistics": {
                    "min": 10,
                    "max": 30,
                    "mean": 20.0,
                    "median": 20.0,
                    "standard_deviation": None,
                },
                "categorical_statistics": None,
                "outlier_summary": {"count": 0, "lower_bound": None, "upper_bound": None},
            },
        ],
        "correlation": {"available": False, "columns": [], "matrix": {}, "truncated": False},
        "warnings": [
            {
                "code": "correlation_unavailable",
                "message": "Correlation needs at least two numeric columns.",
                "column": None,
            }
        ],
    }
    payload.update(overrides)
    return payload


def _preview_payload(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "plan_hash": PLAN_HASH,
        "source": {"row_count": 4, "column_count": 3},
        "result": {"row_count": 4, "column_count": 2},
        "columns": [
            {"name": "region", "kind": "string"},
            {"name": "score", "kind": "numeric"},
        ],
        "rows": [
            {"region": "north", "score": 10},
            {"region": "south", "score": None},
        ],
        "returned_rows": 2,
        "truncated": False,
        "effects": [
            {
                "kind": "drop_columns",
                "rows_before": 4,
                "rows_after": 4,
                "columns_before": ["region", "score", "note"],
                "columns_after": ["region", "score"],
            }
        ],
        "warnings": [],
    }
    payload.update(overrides)
    return payload


def _apply_payload(*, created: bool, **overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dataset_id": DERIVED_ID,
        "parent_dataset_id": DATASET_ID,
        "plan_hash": PLAN_HASH,
        "operation_id": OPERATION_ID,
        "created": created,
        "source": {"row_count": 4, "column_count": 3},
        "result": {"row_count": 4, "column_count": 2},
        "effects": [
            {
                "kind": "drop_columns",
                "rows_before": 4,
                "rows_after": 4,
                "columns_before": ["region", "score", "note"],
                "columns_after": ["region", "score"],
            }
        ],
    }
    payload.update(overrides)
    return payload


def _versions_payload(**overrides: object) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dataset_id": DERIVED_ID,
        "complete": True,
        "versions": [
            {
                "dataset_id": DATASET_ID,
                "parent_dataset_id": None,
                "plan_hash": None,
                "operation_id": None,
                "created_at": "2026-12-13T12:00:00+00:00",
                "is_source": True,
            },
            {
                "dataset_id": DERIVED_ID,
                "parent_dataset_id": DATASET_ID,
                "plan_hash": PLAN_HASH,
                "operation_id": OPERATION_ID,
                "created_at": "2026-12-13T12:05:00+00:00",
                "is_source": False,
            },
        ],
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Quality
# ---------------------------------------------------------------------------


def test_get_quality_requests_the_dataset_and_parses_the_report() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json=_quality_payload())

    with _client(handler) as client:
        report = client.get_quality(DATASET_ID)

    assert captured == {"method": "GET", "path": f"/datasets/{DATASET_ID}/quality"}
    assert isinstance(report, QualityReport)
    assert (report.row_count, report.column_count) == (4, 2)
    assert report.missing.total_cells == 8
    assert report.missing.missing_percentage == pytest.approx(12.5)
    assert report.duplicates.duplicate_rows == 1
    assert report.columns[0].categorical_statistics is not None
    assert report.columns[0].categorical_statistics.most_frequent_values[0].value == "north"
    assert report.columns[1].numeric_statistics is not None
    assert report.columns[1].numeric_statistics.standard_deviation is None
    assert report.columns[1].outlier_summary is not None
    assert report.correlation.available is False
    assert report.warnings[0].column is None


def test_get_quality_rejects_a_payload_that_is_not_an_object() -> None:
    with _client(lambda _request: httpx.Response(200, json=[1, 2])) as client:
        with pytest.raises(FrontendError) as raised:
            client.get_quality(DATASET_ID)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


@pytest.mark.parametrize(
    "payload",
    [
        _quality_payload(column_count=3),
        _quality_payload(missing=None),
        _quality_payload(duplicates={"duplicate_rows": 0}),
        _quality_payload(row_count=True),
        _quality_payload(warnings=[{"code": "x"}]),
    ],
)
def test_get_quality_rejects_malformed_payloads(payload: dict[str, Any]) -> None:
    with _client(lambda _request: httpx.Response(200, json=payload)) as client:
        with pytest.raises(FrontendError) as raised:
            client.get_quality(DATASET_ID)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


def test_preview_sends_the_bare_plan_as_the_body() -> None:
    """The endpoint takes the plan itself; a wrapper object would be wrong."""

    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["query"] = dict(request.url.params)
        captured["body"] = json.loads(request.content)
        return httpx.Response(200, json=_preview_payload())

    with _client(handler) as client:
        preview = client.preview_preparation(DATASET_ID, PLAN, limit=5)

    assert captured["method"] == "POST"
    assert captured["path"] == f"/datasets/{DATASET_ID}/preparations/preview"
    assert captured["query"] == {"limit": "5"}
    # Exactly the plan, with no operation_id and no wrapper key.
    assert captured["body"] == PLAN
    assert "plan" not in captured["body"]

    assert isinstance(preview, PreparationPreview)
    assert preview.source.row_count == 4
    assert preview.result.column_count == 2
    assert [column.name for column in preview.columns] == ["region", "score"]
    assert preview.rows[1]["score"] is None
    assert preview.returned_rows == 2
    assert preview.truncated is False
    assert preview.effects[0].columns_after == ("region", "score")


@pytest.mark.parametrize(("requested", "sent"), [(0, 1), (500, 100), (20, 20)])
def test_preview_clamps_the_limit_to_the_endpoint_range(
    requested: int, sent: int
) -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["limit"] = dict(request.url.params)["limit"]
        return httpx.Response(200, json=_preview_payload())

    with _client(handler) as client:
        client.preview_preparation(DATASET_ID, PLAN, limit=requested)

    assert captured["limit"] == str(sent)


def test_preview_keeps_truncation_and_warnings() -> None:
    payload = _preview_payload(
        truncated=True,
        warnings=[{"code": "sample_truncated", "message": "Only the first 20 rows."}],
    )

    with _client(lambda _request: httpx.Response(200, json=payload)) as client:
        preview = client.preview_preparation(DATASET_ID, PLAN)

    assert preview.truncated is True
    assert preview.warnings[0].code == "sample_truncated"


@pytest.mark.parametrize(
    "payload",
    [
        _preview_payload(returned_rows=5),
        _preview_payload(columns=[{"name": "region", "kind": "unknown"}]),
        _preview_payload(rows=[{"absent": 1}], returned_rows=1),
        _preview_payload(truncated="no"),
        _preview_payload(effects=[{"kind": "drop_columns"}]),
    ],
)
def test_preview_rejects_malformed_payloads(payload: dict[str, Any]) -> None:
    with _client(lambda _request: httpx.Response(200, json=payload)) as client:
        with pytest.raises(FrontendError) as raised:
            client.preview_preparation(DATASET_ID, PLAN)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


def test_preview_rejects_a_response_for_another_dataset() -> None:
    payload = _preview_payload(dataset_id=DERIVED_ID)

    with _client(lambda _request: httpx.Response(200, json=payload)) as client:
        with pytest.raises(FrontendError) as raised:
            client.preview_preparation(DATASET_ID, PLAN)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE
    assert raised.value.detail == "preview dataset id does not match the request"


def test_preview_rejects_an_empty_plan_before_sending() -> None:
    with _client(lambda _request: httpx.Response(200, json=_preview_payload())) as client:
        with pytest.raises(ValueError):
            client.preview_preparation(DATASET_ID, {})


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def test_apply_wraps_the_plan_with_the_operation_id() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(201, json=_apply_payload(created=True))

    with _client(handler) as client:
        result = client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert captured["method"] == "POST"
    assert captured["path"] == f"/datasets/{DATASET_ID}/preparations/apply"
    assert captured["body"] == {"operation_id": OPERATION_ID, "plan": PLAN}

    assert isinstance(result, PreparationApplyResult)
    assert result.created is True
    assert result.dataset_id == DERIVED_ID
    assert result.parent_dataset_id == DATASET_ID
    assert result.operation_id == OPERATION_ID


def test_apply_reports_a_replay_as_not_created() -> None:
    with _client(
        lambda _request: httpx.Response(200, json=_apply_payload(created=False))
    ) as client:
        result = client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert result.created is False
    assert result.dataset_id == DERIVED_ID


def test_apply_refuses_a_body_that_disagrees_with_its_status() -> None:
    with _client(
        lambda _request: httpx.Response(201, json=_apply_payload(created=False))
    ) as client:
        with pytest.raises(FrontendError) as raised:
            client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


def test_apply_refuses_an_undefined_success_status() -> None:
    with _client(lambda _request: httpx.Response(202, json={})) as client:
        with pytest.raises(FrontendError) as raised:
            client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


@pytest.mark.parametrize(
    ("status", "code"),
    [(409, "preparation_conflict"), (400, "invalid_preparation_plan")],
)
def test_apply_maps_preparation_errors(status: int, code: str) -> None:
    with _client(
        lambda _request: httpx.Response(status, json={"error": code, "message": "x"})
    ) as client:
        with pytest.raises(FrontendError) as raised:
            client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert raised.value.kind is ErrorKind.HTTP
    assert raised.value.status_code == status
    assert raised.value.code == code
    # The user-facing text is code-specific and mentions what to do next.
    assert describe_api_error(raised.value) != "The backend rejected the request."


def test_apply_rejects_a_malformed_payload() -> None:
    payload = _apply_payload(created=True)
    payload.pop("parent_dataset_id")

    with _client(lambda _request: httpx.Response(201, json=payload)) as client:
        with pytest.raises(FrontendError) as raised:
            client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


@pytest.mark.parametrize(
    ("overrides", "detail"),
    [
        (
            {"parent_dataset_id": DERIVED_ID},
            "apply parent dataset id does not match the request",
        ),
        (
            {"operation_id": "op-other9999"},
            "apply operation id does not match the request",
        ),
    ],
)
def test_apply_rejects_a_response_for_another_request(
    overrides: dict[str, Any], detail: str
) -> None:
    payload = _apply_payload(created=True, **overrides)

    with _client(lambda _request: httpx.Response(201, json=payload)) as client:
        with pytest.raises(FrontendError) as raised:
            client.apply_preparation(DATASET_ID, OPERATION_ID, PLAN)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE
    assert raised.value.detail == detail


def test_apply_rejects_blank_identifiers_before_sending() -> None:
    with _client(lambda _request: httpx.Response(201, json=_apply_payload(created=True))) as client:
        with pytest.raises(ValueError):
            client.apply_preparation(DATASET_ID, "", PLAN)
        with pytest.raises(ValueError):
            client.apply_preparation("", OPERATION_ID, PLAN)


# ---------------------------------------------------------------------------
# Versions
# ---------------------------------------------------------------------------


def test_get_versions_parses_the_chain_and_finds_the_source() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json=_versions_payload())

    with _client(handler) as client:
        versions = client.get_versions(DERIVED_ID)

    assert captured == {"method": "GET", "path": f"/datasets/{DERIVED_ID}/versions"}
    assert isinstance(versions, DatasetVersions)
    assert versions.complete is True
    assert [entry.dataset_id for entry in versions.versions] == [
        DATASET_ID,
        DERIVED_ID,
    ]
    assert versions.versions[0].is_source is True
    assert versions.versions[0].plan_hash is None
    assert versions.versions[1].parent_dataset_id == DATASET_ID
    assert versions.source is not None
    assert versions.source.dataset_id == DATASET_ID


def test_get_versions_without_a_source_has_no_source_entry() -> None:
    payload = _versions_payload(
        complete=False,
        versions=[
            {
                "dataset_id": DERIVED_ID,
                "parent_dataset_id": DATASET_ID,
                "plan_hash": PLAN_HASH,
                "operation_id": OPERATION_ID,
                "created_at": "2026-12-13T12:05:00+00:00",
                "is_source": False,
            }
        ],
    )

    with _client(lambda _request: httpx.Response(200, json=payload)) as client:
        versions = client.get_versions(DERIVED_ID)

    assert versions.complete is False
    assert versions.source is None


@pytest.mark.parametrize(
    "payload",
    [
        _versions_payload(complete="yes"),
        _versions_payload(versions=[{"dataset_id": DERIVED_ID}]),
        _versions_payload(versions=[{"is_source": False}]),
        [1, 2, 3],
    ],
)
def test_get_versions_rejects_malformed_payloads(payload: object) -> None:
    with _client(lambda _request: httpx.Response(200, json=payload)) as client:
        with pytest.raises(FrontendError) as raised:
            client.get_versions(DERIVED_ID)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE


def test_get_versions_rejects_a_mismatched_identifier() -> None:
    # The default payload describes DERIVED_ID but is returned for DATASET_ID.
    with _client(
        lambda _request: httpx.Response(200, json=_versions_payload())
    ) as client:
        with pytest.raises(FrontendError) as raised:
            client.get_versions(DATASET_ID)

    assert raised.value.kind is ErrorKind.INVALID_RESPONSE
    assert raised.value.detail == "versions dataset id does not match the request"


# ---------------------------------------------------------------------------
# Opening a version
# ---------------------------------------------------------------------------


def _metadata_payload(dataset_id: str = DATASET_ID) -> dict[str, Any]:
    return {
        "dataset_id": dataset_id,
        "filename": "sales-prepared.csv",
        "file_type": "csv",
        "row_count": 3,
        "column_count": 2,
        "columns": [
            {"name": "region", "data_type": "str"},
            {"name": "score", "data_type": "int64"},
        ],
        "created_at": "2026-12-13T12:00:00+00:00",
        "expires_at": "2026-12-13T13:00:00+00:00",
    }


def test_get_dataset_metadata_returns_the_matching_dataset() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_metadata_payload())

    with _client(handler) as client:
        metadata = client.get_dataset_metadata(DATASET_ID)

    assert metadata.dataset_id == DATASET_ID
    assert metadata.file_type == "csv"


def test_get_dataset_metadata_rejects_a_mismatched_identifier() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_metadata_payload(DERIVED_ID))

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_dataset_metadata(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE
    assert excinfo.value.detail == "metadata dataset id does not match the request"


# ---------------------------------------------------------------------------
# AI preparation planning
# ---------------------------------------------------------------------------


def test_plan_preparation_posts_question_and_optional_current_plan() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "status": "planned",
                "plan": {
                    "version": 1,
                    "operations": [{"kind": "drop_duplicates", "columns": None}],
                },
            },
        )

    draft = {
        "version": 1,
        "operations": [{"kind": "drop_duplicates", "columns": ["region"]}],
    }
    with _client(handler) as client:
        proposal = client.plan_preparation(
            DATASET_ID, "Remove duplicates", current_plan=draft
        )

    assert captured["method"] == "POST"
    assert captured["path"] == f"/datasets/{DATASET_ID}/preparations/plan"
    assert captured["body"] == {"question": "Remove duplicates", "current_plan": draft}
    assert proposal.status == "planned"
    assert proposal.plan is not None
    assert proposal.plan["operations"] == [
        {"kind": "drop_duplicates", "columns": None}
    ]
    assert proposal.reason_code is None


def test_plan_preparation_parses_unsupported_envelope() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"status": "unsupported", "reason_code": "ambiguous_question"},
        )

    with _client(handler) as client:
        proposal = client.plan_preparation(DATASET_ID, "Make it cleaner")

    assert proposal.status == "unsupported"
    assert proposal.reason_code == "ambiguous_question"
    assert proposal.plan is None


@pytest.mark.parametrize(
    "payload",
    [
        [],
        {"status": "unknown"},
        {"status": "unsupported", "reason_code": "not-a-code"},
        {"status": "planned"},
        {"status": "planned", "plan": {"operations": []}},
    ],
)
def test_plan_preparation_rejects_malformed_envelopes(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.plan_preparation(DATASET_ID, "Remove duplicates")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE
