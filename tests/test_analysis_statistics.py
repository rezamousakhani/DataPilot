"""Advanced deterministic statistical operations: semantics and API contracts."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.plan import AnalysisPlan
from datapilot.api.app import create_app
from datapilot.core.errors import InvalidAnalysisPlanError
from datapilot.core.settings import Settings


def _engine() -> AnalysisEngine:
    return AnalysisEngine(Settings(_env_file=None))


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["north", "south", "north", "south"],
            "amount": [1.0, 2.0, 3.0, 4.0],
            "other": [2.0, 4.0, 6.0, 8.0],
            "label": ["a", "b", "c", "d"],
        }
    )


def _single(plan: AnalysisPlan, frame: pd.DataFrame | None = None):
    return _engine().execute("ds", frame if frame is not None else _frame(), plan)


def test_stddev_and_variance_distinguish_sample_and_population() -> None:
    sample_var = _single(
        AnalysisPlan(operation="variance", column="amount", sample=True)
    )
    population_var = _single(
        AnalysisPlan(operation="variance", column="amount", sample=False)
    )
    sample_std = _single(
        AnalysisPlan(operation="stddev", column="amount", sample=True)
    )
    population_std = _single(
        AnalysisPlan(operation="stddev", column="amount", sample=False)
    )

    assert sample_var.rows[0]["variance_amount"] == pytest.approx(5.0 / 3.0)
    assert population_var.rows[0]["variance_amount"] == pytest.approx(1.25)
    assert sample_std.rows[0]["stddev_amount"] == pytest.approx(math.sqrt(5.0 / 3.0))
    assert population_std.rows[0]["stddev_amount"] == pytest.approx(
        math.sqrt(1.25)
    )
    assert "sample denominator" in " ".join(sample_var.evidence)
    assert "population denominator" in " ".join(population_var.evidence)
    assert any("requires at least 2" in item for item in sample_std.limitations)


def test_stddev_and_variance_handle_insufficient_constant_and_null_data() -> None:
    one_row = _frame().head(1)
    constant = pd.DataFrame({"amount": [5.0, 5.0, 5.0]})
    all_null = pd.DataFrame({"amount": [None, float("nan"), None]})

    sample_one = _single(
        AnalysisPlan(operation="stddev", column="amount", sample=True), one_row
    )
    population_one = _single(
        AnalysisPlan(operation="variance", column="amount", sample=False), one_row
    )
    constant_result = _single(
        AnalysisPlan(operation="stddev", column="amount"), constant
    )
    null_result = _single(
        AnalysisPlan(operation="variance", column="amount"), all_null
    )

    assert sample_one.rows[0]["stddev_amount"] is None
    assert population_one.rows[0]["variance_amount"] == pytest.approx(0.0)
    assert constant_result.rows[0]["stddev_amount"] == pytest.approx(0.0)
    assert null_result.rows[0]["variance_amount"] is None
    assert any("insufficient data" in item for item in sample_one.limitations)


def test_percentile_uses_continuous_linear_interpolation() -> None:
    for percentile, expected in [(0.0, 1.0), (25.0, 1.75), (50.0, 2.5), (100.0, 4.0)]:
        result = _single(
            AnalysisPlan(
                operation="percentile",
                column="amount",
                percentile=percentile,
            )
        )
        assert result.rows[0]["percentile_amount"] == pytest.approx(expected)
        assert "continuous linear interpolation" in " ".join(result.evidence)
        assert any("continuous linear interpolation" in item for item in result.limitations)


def test_percentile_empty_input_is_null() -> None:
    empty = pd.DataFrame({"amount": [None, float("nan")]})
    result = _single(
        AnalysisPlan(operation="percentile", column="amount", percentile=50.0),
        empty,
    )
    assert result.rows[0]["percentile_amount"] is None


def test_correlation_is_pairwise_pearson_and_handles_degenerate_data() -> None:
    perfect = _single(
        AnalysisPlan(
            operation="correlation",
            column="amount",
            second_column="other",
        )
    )
    assert perfect.rows[0]["correlation_amount_other"] == pytest.approx(1.0)
    assert "Pearson correlation" in " ".join(perfect.evidence)
    assert any("p-values" in item for item in perfect.limitations)

    constant = pd.DataFrame(
        {"amount": [1.0, 1.0, 1.0], "other": [2.0, 3.0, 4.0]}
    )
    constant_result = _single(
        AnalysisPlan(
            operation="correlation",
            column="amount",
            second_column="other",
        ),
        constant,
    )
    assert constant_result.rows[0]["correlation_amount_other"] is None

    insufficient = pd.DataFrame({"amount": [1.0, None], "other": [2.0, 3.0]})
    insufficient_result = _single(
        AnalysisPlan(
            operation="correlation",
            column="amount",
            second_column="other",
        ),
        insufficient,
    )
    assert insufficient_result.rows[0]["correlation_amount_other"] is None


def test_correlation_ignores_rows_missing_either_column() -> None:
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0, None, 100.0],
            "other": [2.0, 4.0, 6.0, 999.0, None],
        }
    )
    result = _single(
        AnalysisPlan(
            operation="correlation",
            column="amount",
            second_column="other",
        ),
        frame,
    )
    assert result.rows[0]["correlation_amount_other"] == pytest.approx(1.0)
    assert result.matched_row_count == 5


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "stddev"},
        {"operation": "stddev", "column": "amount", "percentile": 50.0},
        {"operation": "sum", "column": "amount", "sample": False},
        {"operation": "percentile", "column": "amount"},
        {"operation": "percentile", "column": "amount", "percentile": -0.1},
        {"operation": "percentile", "column": "amount", "percentile": 100.1},
        {"operation": "percentile", "column": "amount", "percentile": 50.0,
         "second_column": "other"},
        {"operation": "correlation", "column": "amount"},
        {"operation": "correlation", "column": "amount", "second_column": "amount"},
        {"operation": "correlation", "column": "amount", "second_column": "other",
         "percentile": 50.0},
    ],
)
def test_statistical_plan_shape_rejects_invalid_combinations(payload: dict) -> None:
    with pytest.raises(ValidationError):
        AnalysisPlan.model_validate(payload)


def test_statistical_operations_require_numeric_columns() -> None:
    for payload in (
        {"operation": "stddev", "column": "label"},
        {"operation": "percentile", "column": "label", "percentile": 50.0},
        {"operation": "correlation", "column": "amount", "second_column": "label"},
    ):
        with pytest.raises(InvalidAnalysisPlanError):
            _single(AnalysisPlan.model_validate(payload))


# ---------------------------------------------------------------------------
# Statistical API edge cases
# ---------------------------------------------------------------------------

STATS_CSV = (
    b"region,amount\n"
    b"north,1.0\n"
    b"north,\n"
    b"south,NaN\n"
    b"south,Infinity\n"
    b"east,-Infinity\n"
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
        files={"file": ("stats.csv", STATS_CSV, "text/csv")},
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def test_percentile_api_binds_its_parameter_before_filter_parameters(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "percentile",
                "column": "amount",
                "percentile": 50.0,
                "filters": [
                    {"column": "region", "operator": "eq", "value": "north"}
                ],
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["rows"] == [{"percentile_amount": 1.0}]
    assert body["matched_row_count"] == 2
    assert body["execution"]["parameter_count"] == 2
    sql = body["execution"]["sql"]
    assert sql.count("?") == 2
    # The percentile placeholder precedes the filter placeholder in SQL order.
    assert sql.index("quantile_cont") < sql.index("WHERE")
    assert "north" not in sql


def test_stddev_and_variance_api_ignore_non_finite_and_missing_values(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        sample = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "stddev", "column": "amount", "sample": True},
        )
        population = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "variance", "column": "amount", "sample": False},
        )

    assert sample.status_code == 200
    assert sample.json()["rows"] == [{"stddev_amount": None}]
    assert sample.json()["matched_row_count"] == 5
    assert population.status_code == 200
    assert population.json()["rows"] == [{"variance_amount": 0.0}]


def test_correlation_api_requires_two_distinct_numeric_columns(
    tmp_path: Path,
) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "correlation",
                "column": "amount",
                "second_column": "amount",
            },
        )

    assert response.status_code == 422
