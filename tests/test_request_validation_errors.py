"""Regression tests for sanitized FastAPI request-validation responses.

The 422 body must identify the failing field without echoing any raw request
value, including values used as unexpected field names.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
import pytest

from datapilot.api.app import (
    _ALLOWED_ERROR_TYPES,
    _MAX_LOCATION_PARTS,
    _MAX_REPORTED_ISSUES,
    _sanitized_issue,
    create_app,
)
from datapilot.core.settings import Settings

SENTINEL = "PRIVATE_FILTER_SENTINEL_7f31"
MAX_SAFE_FILTER_INTEGER = 2**53
CSV = b"region,amount\nnorth,10.5\nsouth,5.0\n"


def _client(tmp_path: Path) -> TestClient:
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
    )
    return TestClient(create_app(settings))


def _upload(client: TestClient) -> str:
    response = client.post(
        "/datasets", files={"file": ("s.csv", CSV, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def _assert_sanitized(response) -> dict[str, object]:
    assert response.status_code == 422
    # The sentinel must not appear in the raw text or any parsed field.
    assert SENTINEL not in response.text
    assert SENTINEL not in json.dumps(response.json())

    body = response.json()
    assert body["error"] == "request_validation_failed"
    assert body["message"] == "The request contains invalid fields."
    assert isinstance(body["issues"], list)
    for issue in body["issues"]:
        assert set(issue) == {"location", "type"}
        assert isinstance(issue["location"], list)
        assert isinstance(issue["type"], str)
        assert "input" not in issue
        assert "ctx" not in issue
        assert "msg" not in issue
    return body


def test_out_of_range_integer_and_sentinel_extra_key_are_sanitized(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {
                        "column": "amount",
                        "operator": "eq",
                        "value": MAX_SAFE_FILTER_INTEGER + 1,
                    }
                ],
                # An attacker-controlled key must be redacted from `loc`.
                SENTINEL: "private",
            },
        )

    body = _assert_sanitized(response)
    assert any(
        issue["location"] == ["body", "filters", 0]
        and issue["type"] == "value_error"
        for issue in body["issues"]
    )
    assert any(
        issue["location"] == ["body", "<redacted>"]
        and issue["type"] == "extra_forbidden"
        for issue in body["issues"]
    )


def test_invalid_filter_value_shape_with_sentinel_is_sanitized(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {
                        "column": "region",
                        "operator": "eq",
                        "value": {"secret": SENTINEL},
                    }
                ],
            },
        )

    body = _assert_sanitized(response)
    assert any(
        issue["location"][:4] == ["body", "filters", 0, "value"]
        for issue in body["issues"]
    )
    assert any(issue["type"] == "string_type" for issue in body["issues"])


def test_extra_field_value_is_never_echoed(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "count_rows", "unexpected": SENTINEL},
        )

    body = _assert_sanitized(response)
    assert {"location": ["body", "<redacted>"], "type": "extra_forbidden"} in (
        body["issues"]
    )


def test_valid_analysis_request_is_unaffected(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {"column": "region", "operator": "eq", "value": "north"}
                ],
            },
        )

    assert response.status_code == 200
    assert response.json()["rows"] == [{"row_count": 1}]


def test_datapilot_error_response_is_unchanged(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {
                        "column": "amount",
                        "operator": "between",
                        "value": [10.0, 1.0],
                    }
                ],
            },
        )

    assert response.status_code == 400
    body = response.json()
    assert body["error"] == "invalid_analysis_plan"
    assert isinstance(body["message"], str)
    assert body["message"]  # the DataPilotError message is still surfaced


# ==========================================================================
# Sanitizer defensive limits and closed error-type allowlist
# ==========================================================================


def test_error_type_allowlist_is_a_frozen_set_of_expected_codes() -> None:
    assert isinstance(_ALLOWED_ERROR_TYPES, frozenset)
    assert {"value_error", "extra_forbidden", "string_type"} <= _ALLOWED_ERROR_TYPES
    assert "validation_error" not in _ALLOWED_ERROR_TYPES


@pytest.mark.parametrize(
    "raw_type",
    [
        "unknown_code",
        "DROP TABLE dataset",
        "has-hyphen",
        "value_error_extra",
        "",
        "x" * 200,
        123,
        None,
        True,
        {"type": "value_error"},
    ],
)
def test_unknown_or_malformed_error_types_become_validation_error(
    raw_type: object,
) -> None:
    issue = _sanitized_issue({"type": raw_type, "loc": ["body", "limit"]})
    assert issue["type"] == "validation_error"
    assert issue["location"] == ["body", "limit"]


@pytest.mark.parametrize(
    "raw_type",
    ["value_error", "extra_forbidden", "string_type", "json_invalid", "missing"],
)
def test_known_error_types_are_preserved(raw_type: str) -> None:
    assert _sanitized_issue({"type": raw_type})["type"] == raw_type


def test_location_is_capped_at_eight_parts() -> None:
    loc = ["body", "filters", 0, "value"] + [f"unexpected_{i}" for i in range(12)]
    issue = _sanitized_issue({"loc": loc, "type": "value_error"})

    assert len(issue["location"]) == _MAX_LOCATION_PARTS == 8
    assert issue["location"] == ["body", "filters", 0, "value"] + [
        "<redacted>"
    ] * 4


@pytest.mark.parametrize(
    "part",
    [SENTINEL, "unexpected", "DROP TABLE dataset", "", True, False, 1.5, None, {}],
)
def test_unexpected_location_parts_are_redacted(part: object) -> None:
    issue = _sanitized_issue({"loc": ["body", part], "type": "value_error"})
    assert issue["location"] == ["body", "<redacted>"]


@pytest.mark.parametrize("index", [0, 1, 42, 10_000])
def test_integer_location_parts_are_supported(index: int) -> None:
    issue = _sanitized_issue(
        {"loc": ["body", "filters", index, "value"], "type": "value_error"}
    )
    assert issue["location"] == ["body", "filters", index, "value"]


@pytest.mark.parametrize("location", [None, "body", 5, {"body": 1}])
def test_non_sequence_location_is_not_echoed(location: object) -> None:
    issue = _sanitized_issue({"loc": location, "type": "value_error"})
    assert issue["location"] == []


def test_registered_handler_caps_issues_at_twenty(tmp_path: Path) -> None:
    """The final HTTP response applies the same cap, not just the helper."""

    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                # Each unexpected field is a separate issue; Pydantic emits all
                # of them instead of short-circuiting on a list-length error.
                **{
                    f"unexpected_{index}": SENTINEL
                    for index in range(_MAX_REPORTED_ISSUES + 5)
                },
            },
        )

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "request_validation_failed"
    assert len(body["issues"]) == _MAX_REPORTED_ISSUES == 20
    for issue in body["issues"]:
        assert set(issue) == {"location", "type"}


def test_registered_handler_discards_input_and_msg_and_caps_issues(
    tmp_path: Path,
) -> None:
    """Call the registered handler directly with deliberately hostile errors."""

    app = _client(tmp_path).app
    handler = app.exception_handlers[RequestValidationError]
    exc = RequestValidationError(
        [
            {
                "loc": ("body", SENTINEL, index),
                "msg": f"raw message {SENTINEL}",
                "type": "extra_forbidden",
                "input": SENTINEL,
                "ctx": {"secret": SENTINEL},
            }
            for index in range(_MAX_REPORTED_ISSUES + 10)
        ]
    )

    response = asyncio.run(handler(None, exc))
    text = response.body.decode("utf-8")

    assert response.status_code == 422
    assert SENTINEL not in text
    parsed = json.loads(text)
    assert parsed["error"] == "request_validation_failed"
    assert len(parsed["issues"]) == _MAX_REPORTED_ISSUES
    first = parsed["issues"][0]
    assert first["location"] == ["body", "<redacted>", 0]
    assert all(set(issue) == {"location", "type"} for issue in parsed["issues"])


# ==========================================================================
# Nested pipeline validation locations
# ==========================================================================


@pytest.mark.parametrize(
    "part",
    [
        "steps",
        "id",
        "input",
        "plan",
        "version",
        "second_column",
        "sample",
        "percentile",
    ],
)
def test_pipeline_schema_field_names_are_safe_location_parts(part: str) -> None:
    issue = _sanitized_issue({"loc": ["body", part], "type": "value_error"})

    assert issue["location"] == ["body", part]


def test_nested_pipeline_validation_errors_keep_structural_locations(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline",
            json={
                "version": 1,
                "steps": [
                    {
                        "id": "step_one",
                        "input": "dataset",
                        "plan": {
                            "operation": "percentile",
                            "column": "amount",
                            "percentile": 100.1,
                        },
                    }
                ],
            },
        )

    body = _assert_sanitized(response)
    assert any(
        issue["location"] == ["body", "steps", 0, "plan"]
        and issue["type"] == "value_error"
        for issue in body["issues"]
    )


def test_nested_pipeline_plan_operation_location_is_structural(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline",
            json={
                "version": 1,
                "steps": [
                    {
                        "id": "step_one",
                        "input": "dataset",
                        "plan": {"operation": "drop_everything"},
                    }
                ],
            },
        )

    body = _assert_sanitized(response)
    assert any(
        issue["location"] == ["body", "steps", 0, "plan", "operation"]
        and issue["type"] == "literal_error"
        for issue in body["issues"]
    )


def test_nested_pipeline_extra_keys_are_redacted(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline",
            json={
                "version": 1,
                "steps": [
                    {
                        "id": "step_one",
                        "input": "dataset",
                        "plan": {
                            "operation": "count_rows",
                            SENTINEL: SENTINEL,
                        },
                        SENTINEL: SENTINEL,
                    }
                ],
            },
        )

    body = _assert_sanitized(response)
    assert any(
        issue["location"] == ["body", "steps", 0, "plan", "<redacted>"]
        and issue["type"] == "extra_forbidden"
        for issue in body["issues"]
    )
    assert any(
        issue["location"] == ["body", "steps", 0, "<redacted>"]
        and issue["type"] == "extra_forbidden"
        for issue in body["issues"]
    )


def test_nested_pipeline_invalid_step_id_reports_the_id_field(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline",
            json={
                "version": 1,
                "steps": [
                    {
                        "id": "NOT VALID",
                        "input": "dataset",
                        "plan": {"operation": "count_rows"},
                    }
                ],
            },
        )

    body = _assert_sanitized(response)
    assert any(
        issue["location"] == ["body", "steps", 0, "id"]
        and issue["type"] == "string_pattern_mismatch"
        for issue in body["issues"]
    )
