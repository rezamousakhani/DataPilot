"""Bounded multi-step analysis pipelines: validation, execution, and API."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.pipeline import AnalysisPipeline, PipelineStep
from datapilot.analysis.plan import AnalysisPlan
from datapilot.api.app import create_app
from datapilot.core.errors import InvalidAnalysisPlanError
from datapilot.core.settings import Settings

CSV = (
    b"region,amount\n"
    b"north,10.0\n"
    b"south,20.0\n"
    b"north,30.0\n"
    b"south,40.0\n"
)


def _engine() -> AnalysisEngine:
    return AnalysisEngine(Settings(_env_file=None))


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["north", "south", "north", "south"],
            "amount": [10.0, 20.0, 30.0, 40.0],
        }
    )


def _grouped_pipeline() -> AnalysisPipeline:
    return AnalysisPipeline(
        steps=[
            PipelineStep(
                id="grouped",
                input="dataset",
                plan=AnalysisPlan(
                    operation="group_by",
                    group_by=["region"],
                    aggregations=[{"function": "sum", "column": "amount"}],
                ),
            ),
            PipelineStep(
                id="median",
                input="grouped",
                plan=AnalysisPlan(
                    operation="percentile",
                    column="sum_amount",
                    percentile=50.0,
                ),
            ),
        ]
    )


def _client(tmp_path: Path) -> TestClient:
    return TestClient(
        create_app(
            Settings(
                _env_file=None,
                dataset_storage_dir=tmp_path / "sessions",
            )
        )
    )


def _upload(client: TestClient) -> str:
    response = client.post(
        "/datasets",
        files={"file": ("sales.csv", CSV, "text/csv")},
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def test_pipeline_executes_dependent_steps_with_provenance() -> None:
    result = _engine().execute_pipeline("ds", _frame(), _grouped_pipeline())

    assert result.dataset_id == "ds"
    assert result.final_step_id == "median"
    assert result.final_output_columns == ["percentile_sum_amount"]
    assert result.execution.step_count == 2
    assert result.execution.truncated is False
    assert len(result.steps) == 2
    first, second = result.steps
    assert first.step_id == "grouped"
    assert first.output_columns == ["region", "sum_amount"]
    assert first.rows == [
        {"region": "north", "sum_amount": 40.0},
        {"region": "south", "sum_amount": 60.0},
    ]
    assert second.step_id == "median"
    assert second.input == "grouped"
    assert second.rows == [{"percentile_sum_amount": 50.0}]
    assert any("Step 1 'grouped'" in item for item in result.evidence)
    assert any("Step 2 'median'" in item for item in result.evidence)
    assert any("bounded output" in item for item in result.limitations)
    assert result.final_analysis_result("ds").evidence[0].startswith(
        "The pipeline executed"
    )


def test_pipeline_step_can_read_the_original_dataset_after_another_step() -> None:
    pipeline = AnalysisPipeline(
        steps=[
            PipelineStep(
                id="counts",
                input="dataset",
                plan=AnalysisPlan(operation="count_rows"),
            ),
            PipelineStep(
                id="total",
                input="dataset",
                plan=AnalysisPlan(operation="sum", column="amount"),
            ),
        ]
    )
    result = _engine().execute_pipeline("ds", _frame(), pipeline)

    assert result.steps[0].rows == [{"row_count": 4}]
    assert result.steps[1].source_row_count == 4
    assert result.steps[1].rows == [{"sum_amount": 100.0}]


def test_pipeline_output_schema_is_validated_before_execution() -> None:
    pipeline = AnalysisPipeline(
        steps=[
            PipelineStep(
                id="grouped",
                plan=AnalysisPlan(
                    operation="group_by",
                    group_by=["region"],
                    aggregations=[{"function": "sum", "column": "amount"}],
                ),
            ),
            PipelineStep(
                id="bad",
                input="grouped",
                plan=AnalysisPlan(operation="sum", column="missing_column"),
            ),
        ]
    )
    with pytest.raises(InvalidAnalysisPlanError, match="Step 'bad'"):
        _engine().execute_pipeline("ds", _frame(), pipeline)


def test_pipeline_truncated_intermediate_output_bounds_downstream_step() -> None:
    pipeline = AnalysisPipeline(
        steps=[
            PipelineStep(
                id="grouped",
                plan=AnalysisPlan(
                    operation="group_by",
                    group_by=["region"],
                    aggregations=[{"function": "sum", "column": "amount"}],
                    limit=1,
                ),
            ),
            PipelineStep(
                id="counts",
                input="grouped",
                plan=AnalysisPlan(operation="count_rows"),
            ),
        ]
    )
    result = _engine().execute_pipeline("ds", _frame(), pipeline)

    assert result.execution.truncated is True
    assert result.steps[0].execution.truncated is True
    assert result.steps[0].result_row_count == 1
    assert result.steps[1].rows == [{"row_count": 1}]
    assert any(
        "Rows beyond an intermediate step's limit are not passed downstream."
        in item
        for item in result.limitations
    )


def test_pipeline_step_evidence_labels_dataset_and_intermediate_inputs() -> None:
    result = _engine().execute_pipeline("ds", _frame(), _grouped_pipeline())

    assert result.dataset_row_count == 4
    first, second = result.steps
    assert first.source_row_count == 4
    assert second.source_row_count == 2
    assert first.evidence[0] == "The stored dataset snapshot contains 4 rows."
    assert second.evidence[0] == "The input from step 'grouped' contains 2 rows."
    assert not any(
        "stored dataset snapshot contains 2 rows" in item
        for item in second.evidence
    )
    assert any(
        "The stored dataset snapshot contains 4 row(s)." in item
        for item in result.evidence
    )
    assert any(
        "read 'grouped' (2 row(s))" in item for item in result.evidence
    )

    final = result.final_analysis_result("ds")
    assert final.source_row_count == 2
    assert final.input_source == "grouped"
    assert final.dataset_row_count == 4
    assert final.evidence[0].startswith("The pipeline executed")
    assert "The input from step 'grouped' contains 2 rows." in final.evidence


def _filtered_then(second_plan: AnalysisPlan) -> AnalysisPipeline:
    return AnalysisPipeline(
        steps=[
            PipelineStep(
                id="north",
                input="dataset",
                plan=AnalysisPlan(
                    operation="group_by",
                    group_by=["region"],
                    aggregations=[{"function": "sum", "column": "amount"}],
                    filters=[
                        {"column": "region", "operator": "eq", "value": "north"}
                    ],
                ),
            ),
            PipelineStep(id="next", input="north", plan=second_plan),
        ]
    )


def test_filtered_intermediate_step_followed_by_count_rows() -> None:
    result = _engine().execute_pipeline(
        "ds",
        _frame(),
        _filtered_then(AnalysisPlan(operation="count_rows")),
    )

    assert result.steps[0].rows == [{"region": "north", "sum_amount": 40.0}]
    assert result.steps[0].matched_row_count == 2
    assert result.steps[1].source_row_count == 1
    assert result.steps[1].rows == [{"row_count": 1}]


def test_filtered_intermediate_step_followed_by_group_by() -> None:
    result = _engine().execute_pipeline(
        "ds",
        _frame(),
        _filtered_then(
            AnalysisPlan(
                operation="group_by",
                group_by=["region"],
                aggregations=[{"function": "sum", "column": "sum_amount"}],
            )
        ),
    )

    assert result.steps[1].rows == [
        {"region": "north", "sum_sum_amount": 40.0}
    ]


def test_zero_row_filtered_intermediate_step_feeds_downstream_step() -> None:
    pipeline = AnalysisPipeline(
        steps=[
            PipelineStep(
                id="none",
                input="dataset",
                plan=AnalysisPlan(
                    operation="group_by",
                    group_by=["region"],
                    aggregations=[{"function": "sum", "column": "amount"}],
                    filters=[
                        {"column": "region", "operator": "eq", "value": "west"}
                    ],
                ),
            ),
            PipelineStep(
                id="after",
                input="none",
                plan=AnalysisPlan(operation="count_rows"),
            ),
        ]
    )

    result = _engine().execute_pipeline("ds", _frame(), pipeline)

    assert result.steps[0].rows == []
    assert result.steps[0].matched_row_count == 0
    assert result.steps[1].source_row_count == 0
    assert result.steps[1].rows == [{"row_count": 0}]


def _filtered_pipeline_payload(second_plan: dict, *, region: str = "north") -> dict:
    return {
        "version": 1,
        "steps": [
            {
                "id": "north",
                "input": "dataset",
                "plan": {
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "amount"}],
                    "filters": [
                        {"column": "region", "operator": "eq", "value": region}
                    ],
                },
            },
            {"id": "next", "input": "north", "plan": second_plan},
        ],
    }


@pytest.mark.parametrize(
    "second_plan, region, expected_rows",
    [
        (
            {"operation": "count_rows"},
            "north",
            [{"row_count": 1}],
        ),
        (
            {
                "operation": "group_by",
                "group_by": ["region"],
                "aggregations": [{"function": "sum", "column": "sum_amount"}],
            },
            "north",
            [{"region": "north", "sum_sum_amount": 40.0}],
        ),
        (
            {"operation": "count_rows"},
            "west",
            [{"row_count": 0}],
        ),
    ],
    ids=["count_rows", "group_by", "zero_row_count"],
)
def test_filtered_pipeline_executes_through_public_api(
    tmp_path: Path,
    second_plan: dict,
    region: str,
    expected_rows: list[dict],
) -> None:
    payload = _filtered_pipeline_payload(second_plan, region=region)

    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        validate_response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline/validate",
            json=payload,
        )
        assert validate_response.status_code == 200
        assert validate_response.json()["valid"] is True

        response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline", json=payload
        )
        assert response.status_code == 200
        body = response.json()
        assert body["dataset_row_count"] == 4
        assert body["steps"][1]["rows"] == expected_rows


@pytest.mark.parametrize(
    "payload",
    [
        {"steps": []},
        {"steps": [{"id": "dataset", "input": "dataset",
                    "plan": {"operation": "count_rows"}}]},
        {"steps": [{"id": "a", "input": "a",
                    "plan": {"operation": "count_rows"}}]},
        {"steps": [{"id": "a", "input": "future",
                    "plan": {"operation": "count_rows"}}]},
        {"steps": [{"id": "a", "input": "dataset",
                    "plan": {"operation": "count_rows"}},
                   {"id": "a", "input": "dataset",
                    "plan": {"operation": "count_rows"}}]},
        {"steps": [{"id": "a", "input": "dataset",
                    "plan": {"operation": "count_rows", "sql": "SELECT 1"}}]},
        {"steps": [{"id": "a", "input": "dataset",
                    "plan": {"operation": "count_rows"}, "extra": True}]},
        {"steps": [{"id": "A", "input": "dataset",
                    "plan": {"operation": "count_rows"}}]},
        {"steps": [
            {"id": f"s{index}", "input": "dataset",
             "plan": {"operation": "count_rows"}}
            for index in range(9)
        ]},
    ],
)
def test_pipeline_shape_rejects_invalid_or_unbounded_plans(payload: dict) -> None:
    with pytest.raises(ValidationError):
        AnalysisPipeline.model_validate(payload)


def test_pipeline_api_validates_and_executes_both_endpoints(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        payload = _grouped_pipeline().model_dump(mode="json")

        validate_response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline/validate", json=payload
        )
        assert validate_response.status_code == 200
        assert validate_response.json()["valid"] is True

        pipeline_response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline", json=payload
        )
        assert pipeline_response.status_code == 200
        body = pipeline_response.json()
        assert body["final_step_id"] == "median"
        assert body["steps"][-1]["rows"] == [{"percentile_sum_amount": 50.0}]

        # The single-step endpoint stays strictly single-step and unchanged.
        pipeline_on_single = client.post(
            f"/datasets/{dataset_id}/analysis", json=payload
        )
        assert pipeline_on_single.status_code == 422

        single_response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "count_rows"},
        )
        assert single_response.status_code == 200
        assert single_response.json()["rows"] == [{"row_count": 4}]
        assert "steps" not in single_response.json()


def test_pipeline_validation_endpoint_reports_invalid_dependency(tmp_path: Path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        payload = {
            "steps": [
                {
                    "id": "a",
                    "input": "dataset",
                    "plan": {"operation": "sum", "column": "missing_column"},
                }
            ]
        }
        response = client.post(
            f"/datasets/{dataset_id}/analysis/pipeline/validate", json=payload
        )
        assert response.status_code == 200
        body = response.json()
        assert body["valid"] is False
        assert "Step 'a'" in body["reason"]
