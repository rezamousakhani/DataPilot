"""Frontend client support for the deterministic ``/analysis`` endpoint.

The client forwards an explicit plan and validates the response identity and
shape. The ``execution`` block carries truncation and the row limit, so the
shared analysis projection is built from those fields rather than guessing.
"""

from __future__ import annotations

import copy
import json
from typing import Any

import httpx
import pytest

from frontend.api_client import (
    AnalysisExecution,
    ApiClient,
    DeterministicAnalysis,
)
from frontend.errors import ErrorKind, FrontendError

DATASET_ID = "a" * 32

PLAN: dict[str, Any] = {
    "operation": "group_by",
    "group_by": ["region"],
    "aggregations": [{"function": "sum", "column": "amount"}],
    "sort": [{"column": "sum_amount", "direction": "desc"}],
    "limit": 10,
}


def _payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "operation": "group_by",
        "columns_used": ["region", "amount"],
        "group_by": ["region"],
        "date_grouping": None,
        "filters_applied": [{"column": "returned", "operator": "eq"}],
        "source_row_count": 10,
        "matched_row_count": 4,
        "result_row_count": 2,
        "rows": [
            {"region": "north", "sum_amount": 12.5},
            {"region": "south", "sum_amount": 7.0},
        ],
        "execution": {
            "engine": "duckdb",
            "duration_ms": 1.5,
            "sql": 'SELECT "region", SUM("amount") FROM dataset GROUP BY "region"',
            "parameter_count": 1,
            "row_limit": 100,
            "truncated": False,
        },
        "evidence": ["Computed by the analysis engine."],
        "limitations": ["Results describe the stored snapshot."],
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------


def test_parses_an_analysis_response_into_the_shared_projection() -> None:
    result = DeterministicAnalysis.from_payload(_payload())

    assert result.dataset_id == DATASET_ID
    assert result.analysis.operation == "group_by"
    assert result.analysis.group_by == ("region",)
    assert result.analysis.rows[0]["sum_amount"] == 12.5
    assert result.analysis.truncated is False
    assert result.analysis.row_limit == 100
    assert result.analysis.filters_applied[0].column == "returned"
    assert result.analysis.filters_applied[0].operator == "eq"
    assert result.execution.engine == "duckdb"
    assert result.execution.parameter_count == 1
    assert result.execution.sql.startswith("SELECT")


def test_truncation_and_row_limit_come_from_execution() -> None:
    payload = _payload(
        result_row_count=2,
        execution={
            "engine": "duckdb",
            "duration_ms": 2.0,
            "sql": "SELECT 1",
            "parameter_count": 0,
            "row_limit": 2,
            "truncated": True,
        },
    )

    result = DeterministicAnalysis.from_payload(payload)

    assert result.analysis.truncated is True
    assert result.analysis.row_limit == 2
    assert result.execution.truncated is True


@pytest.mark.parametrize(
    "execution",
    [
        None,
        "not-an-object",
        {"duration_ms": 1.0, "sql": "SELECT 1", "parameter_count": 0, "row_limit": 10, "truncated": False},
        {"engine": "duckdb", "duration_ms": -1.0, "sql": "SELECT 1", "parameter_count": 0, "row_limit": 10, "truncated": False},
        {"engine": "duckdb", "duration_ms": 1.0, "sql": "", "parameter_count": 0, "row_limit": 10, "truncated": False},
        {"engine": "duckdb", "duration_ms": 1.0, "sql": "SELECT 1", "parameter_count": 0, "row_limit": 0, "truncated": False},
        {"engine": "duckdb", "duration_ms": 1.0, "sql": "SELECT 1", "parameter_count": 0, "row_limit": 10, "truncated": "no"},
    ],
)
def test_malformed_execution_is_rejected(execution: Any) -> None:
    with pytest.raises(FrontendError) as excinfo:
        DeterministicAnalysis.from_payload(_payload(execution=execution))

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_row_count_mismatch_is_rejected() -> None:
    with pytest.raises(FrontendError) as excinfo:
        DeterministicAnalysis.from_payload(_payload(result_row_count=3))

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_missing_dataset_id_is_rejected() -> None:
    payload = _payload()
    del payload["dataset_id"]
    with pytest.raises(FrontendError) as excinfo:
        DeterministicAnalysis.from_payload(payload)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_execution_model_rejects_non_finite_duration() -> None:
    with pytest.raises(FrontendError):
        AnalysisExecution.from_payload(
            {
                "engine": "duckdb",
                "duration_ms": float("nan"),
                "sql": "SELECT 1",
                "parameter_count": 0,
                "row_limit": 10,
                "truncated": False,
            }
        )


# ---------------------------------------------------------------------------
# Client call
# ---------------------------------------------------------------------------


def _client(handler) -> ApiClient:
    return ApiClient("http://backend.test", transport=httpx.MockTransport(handler))


def test_run_analysis_posts_the_plan_to_the_analysis_endpoint() -> None:
    seen: list[tuple[str, str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json=_payload())

    with _client(handler) as client:
        result = client.run_analysis(DATASET_ID, PLAN)

    assert seen == [("POST", f"/datasets/{DATASET_ID}/analysis", PLAN)]
    assert result.dataset_id == DATASET_ID
    assert result.analysis.result_row_count == 2


def test_run_analysis_does_not_mutate_the_caller_plan() -> None:
    plan = copy.deepcopy(PLAN)

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_payload())

    with _client(handler) as client:
        client.run_analysis(DATASET_ID, plan)

    assert plan == PLAN


def test_run_analysis_rejects_a_response_for_another_dataset() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_payload(dataset_id="b" * 32))

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.run_analysis(DATASET_ID, PLAN)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_run_analysis_maps_a_backend_plan_error_to_its_code() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            400,
            json={
                "error": "invalid_analysis_plan",
                "message": "Column 'missing' does not exist.",
            },
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.run_analysis(DATASET_ID, PLAN)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "invalid_analysis_plan"


def test_run_analysis_rejects_invalid_arguments() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:  # pragma: no cover
        raise AssertionError("no request should be sent")

    with _client(handler) as client:
        with pytest.raises(ValueError):
            client.run_analysis("", PLAN)
        with pytest.raises(ValueError):
            client.run_analysis(DATASET_ID, {})
        with pytest.raises(ValueError):
            client.run_analysis(DATASET_ID, [])  # type: ignore[arg-type]


def test_run_analysis_maps_transport_failures() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.run_analysis(DATASET_ID, PLAN)

    assert excinfo.value.kind is ErrorKind.UNAVAILABLE
