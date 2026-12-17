"""HTTP contract tests for the analysis engine and dataset schema endpoints."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from datapilot.api.app import create_app
from datapilot.core.settings import Settings

CSV = (
    b"region,product,amount,order_date\n"
    b"north,pens,10.5,2024-01-05\n"
    b"north,books,20.0,2024-01-20\n"
    b"south,pens,5.0,2024-02-01\n"
)


def _client(tmp_path: Path, **overrides: object):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )
    return TestClient(create_app(settings))


def _upload(client: TestClient) -> str:
    response = client.post(
        "/datasets",
        files={"file": ("sales.csv", CSV, "text/csv")},
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def test_analysis_returns_traceable_deterministic_result(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "group_by",
                "group_by": ["region"],
                "aggregations": [{"function": "sum", "column": "amount"}],
                "sort": [{"column": "sum_amount", "direction": "desc"}],
            },
        )

        assert response.status_code == 200
        body = response.json()
        assert body["rows"] == [
            {"region": "north", "sum_amount": 30.5},
            {"region": "south", "sum_amount": 5.0},
        ]
        assert body["dataset_id"] == dataset_id
        assert body["operation"] == "group_by"
        assert body["columns_used"] == ["region", "amount"]
        assert body["source_row_count"] == 3
        assert body["matched_row_count"] == 3
        assert body["result_row_count"] == 2
        assert body["execution"]["engine"] == "duckdb"
        assert body["execution"]["truncated"] is False
        assert body["execution"]["sql"].upper().startswith("SELECT")
        assert body["evidence"]
        assert body["limitations"]


def test_analysis_is_repeatable_for_the_same_session(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        payload = {"operation": "sum", "column": "amount"}

        first = client.post(f"/datasets/{dataset_id}/analysis", json=payload)
        second = client.post(f"/datasets/{dataset_id}/analysis", json=payload)

        assert first.json()["rows"] == second.json()["rows"] == [{"sum_amount": 35.5}]


def test_analysis_rejects_unknown_column_with_client_error(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "sum", "column": "revenue"},
        )

        assert response.status_code == 400
        body = response.json()
        assert body["error"] == "invalid_analysis_plan"
        assert "revenue" in body["message"]


def test_analysis_rejects_malformed_plan_with_422(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        for payload in (
            {"operation": "drop_everything"},
            {"operation": "count_rows", "limit": 0},
            {"operation": "count_rows", "limit": 5000},
            {"operation": "count_rows", "sql": "SELECT 1"},
            {"operation": "sum"},
        ):
            response = client.post(
                f"/datasets/{dataset_id}/analysis", json=payload
            )
            assert response.status_code == 422, payload


def test_analysis_rejects_sql_injection_in_column(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "sum", "column": 'amount"; DROP TABLE dataset; --'},
        )

        assert response.status_code == 400
        assert response.json()["error"] == "invalid_analysis_plan"

        # The dataset is untouched and still queryable.
        follow_up = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "count_rows"},
        )
        assert follow_up.status_code == 200
        assert follow_up.json()["rows"] == [{"row_count": 3}]


def test_analysis_rejects_hostile_filter_value_without_executing_it(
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
                        "value": "'; DROP TABLE dataset; --",
                    }
                ],
            },
        )

        assert response.status_code == 200
        assert response.json()["rows"] == [{"row_count": 0}]
        assert response.json()["execution"]["parameter_count"] == 1
        assert "parameters" not in response.json()["execution"]


def test_analysis_of_missing_or_invalid_session(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        missing = client.post(
            "/datasets/" + "0" * 32 + "/analysis",
            json={"operation": "count_rows"},
        )
        assert missing.status_code == 404
        assert missing.json()["error"] == "dataset_not_found"

        invalid = client.post(
            "/datasets/not-a-session/analysis",
            json={"operation": "count_rows"},
        )
        assert invalid.status_code == 400
        assert invalid.json()["error"] == "invalid_session_id"


def test_analysis_after_delete_returns_not_found(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        assert client.delete(f"/datasets/{dataset_id}").status_code == 204

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "count_rows"},
        )
        assert response.status_code == 404


def test_schema_endpoint_reports_analysis_kinds(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.get(f"/datasets/{dataset_id}/schema")

        assert response.status_code == 200
        body = response.json()
        assert body["dataset_id"] == dataset_id
        assert body["row_count"] == 3
        assert body["columns"] == [
            {"name": "region", "kind": "string"},
            {"name": "product", "kind": "string"},
            {"name": "amount", "kind": "numeric"},
            {"name": "order_date", "kind": "datetime"},
        ]


def test_schema_endpoint_for_unknown_session(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        response = client.get("/datasets/" + "f" * 32 + "/schema")
        assert response.status_code == 404


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "missing_values"},
        {"operation": "count_distinct", "column": "product"},
        {"operation": "top_n", "group_by": ["region"],
         "aggregations": [{"function": "sum", "column": "amount"}], "limit": 1},
        {"operation": "group_by",
         "date_grouping": {"column": "order_date", "granularity": "month"},
         "aggregations": [{"function": "count"}]},
    ],
)
def test_supported_operations_are_reachable_over_http(
    tmp_path: Path, payload: dict[str, object]
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis", json=payload
        )

        assert response.status_code == 200
        assert response.json()["operation"] == payload["operation"]


def test_analysis_validation_accepts_a_compatible_plan(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis/validate",
            json={"operation": "sum", "column": "amount"},
        )

        assert response.status_code == 200
        assert response.json() == {
            "dataset_id": dataset_id,
            "valid": True,
            "reason": None,
        }


def test_analysis_validation_rejects_an_incompatible_plan(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis/validate",
            json={"operation": "sum", "column": "region"},
        )

        assert response.status_code == 200
        body = response.json()
        assert body["dataset_id"] == dataset_id
        assert body["valid"] is False
        assert "numeric" in body["reason"]


def test_analysis_validation_rejects_malformed_plan_shape(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis/validate",
            json={"operation": "sum"},
        )

        assert response.status_code == 422
