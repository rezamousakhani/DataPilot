"""Quality panel visibility and correlation matrix parsing.

The backend already computes numeric, categorical, outlier, and correlation
facts; the Prepare page now renders them. These tests assert that what the
backend sent is what appears, and that the client rejects an inconsistent
matrix rather than displaying it.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import (
    CategoricalStatistics,
    ColumnQuality,
    CorrelationSummary,
    DatasetColumn,
    DatasetColumnSchema,
    DatasetMetadata,
    DatasetSchema,
    DatasetVersion,
    DatasetVersions,
    DuplicateSummary,
    FrequentValue,
    MissingSummary,
    NumericStatistics,
    OutlierSummary,
    QualityReport,
    QualityWarning,
)
from frontend.errors import ErrorKind, FrontendError
from frontend.views import prepare as view

DATASET_ID = "a" * 32

SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import prepare\n"
    "prepare.render()\n"
)


def _metadata() -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=DATASET_ID,
        filename="sales.csv",
        file_type="csv",
        row_count=4,
        column_count=3,
        columns=(
            DatasetColumn(name="region", data_type="object"),
            DatasetColumn(name="score", data_type="int64"),
            DatasetColumn(name="amount", data_type="float64"),
        ),
        created_at="2026-12-15T10:00:00+00:00",
        expires_at="2026-12-15T11:00:00+00:00",
    )


def _schema() -> DatasetSchema:
    return DatasetSchema(
        dataset_id=DATASET_ID,
        row_count=4,
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="score", kind="numeric"),
            DatasetColumnSchema(name="amount", kind="numeric"),
        ),
    )


def _report(*, correlation_available: bool = True) -> QualityReport:
    if correlation_available:
        correlation = CorrelationSummary(
            available=True,
            columns=("score", "amount"),
            truncated=True,
            matrix={
                "score": {"score": 1.0, "amount": 0.5},
                "amount": {"score": 0.5, "amount": 1.0},
            },
        )
    else:
        correlation = CorrelationSummary(
            available=False, columns=(), truncated=False
        )
    return QualityReport(
        dataset_id=DATASET_ID,
        row_count=4,
        column_count=3,
        missing=MissingSummary(
            total_cells=12,
            missing_cells=1,
            missing_percentage=8.3,
            columns_with_missing=1,
            complete_columns=2,
        ),
        duplicates=DuplicateSummary(duplicate_rows=1, duplicate_percentage=25.0),
        columns=(
            ColumnQuality(
                name="region",
                data_type="string",
                missing_count=0,
                missing_percentage=0.0,
                numeric_statistics=None,
                categorical_statistics=CategoricalStatistics(
                    unique_count=2,
                    most_frequent_values=(
                        FrequentValue(value="north", count=3),
                        FrequentValue(value="south", count=1),
                    ),
                ),
                outlier_summary=None,
            ),
            ColumnQuality(
                name="score",
                data_type="integer",
                missing_count=0,
                missing_percentage=0.0,
                numeric_statistics=NumericStatistics(
                    minimum=1.0,
                    maximum=10.0,
                    mean=5.5,
                    median=5.5,
                    standard_deviation=4.5,
                ),
                categorical_statistics=None,
                outlier_summary=OutlierSummary(
                    count=1, lower_bound=-3.0, upper_bound=12.0
                ),
            ),
            ColumnQuality(
                name="amount",
                data_type="number",
                missing_count=1,
                missing_percentage=25.0,
                numeric_statistics=NumericStatistics(
                    minimum=2.0,
                    maximum=8.0,
                    mean=5.0,
                    median=5.0,
                    standard_deviation=3.0,
                ),
                categorical_statistics=None,
                outlier_summary=OutlierSummary(
                    count=0, lower_bound=-2.0, upper_bound=12.0
                ),
            ),
        ),
        correlation=correlation,
        warnings=(
            QualityWarning(
                code="correlation_truncated",
                message="Correlation is limited to the first 20 numeric columns.",
                column=None,
            ),
        ),
    )


def _versions() -> DatasetVersions:
    return DatasetVersions(
        dataset_id=DATASET_ID,
        complete=True,
        versions=(
            DatasetVersion(
                dataset_id=DATASET_ID,
                parent_dataset_id=None,
                plan_hash=None,
                operation_id=None,
                created_at="2026-12-15T10:00:00+00:00",
                is_source=True,
            ),
        ),
    )


class _Client:
    def __init__(self, report: QualityReport) -> None:
        self._report = report
        self.quality_calls: list[str] = []

    def __enter__(self) -> "_Client":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        return None

    def get_quality(self, dataset_id: str) -> QualityReport:
        self.quality_calls.append(dataset_id)
        return self._report

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        return _schema()

    def get_versions(self, dataset_id: str) -> DatasetVersions:
        return _versions()


def _render(
    monkeypatch: pytest.MonkeyPatch, report: QualityReport | None = None
) -> tuple[AppTest, _Client]:
    client = _Client(report or _report())
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    return app.run(), client


def _table(app: AppTest, required: set[str]):
    return next(
        table.value
        for table in app.dataframe
        if required <= set(table.value.columns)
    )


# ---------------------------------------------------------------------------
# Quality panel
# ---------------------------------------------------------------------------


def test_numeric_summaries_are_rendered_from_the_backend_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, client = _render(monkeypatch)

    assert list(app.exception) == []
    assert client.quality_calls == [DATASET_ID]
    assert "Numeric summaries (2 columns)" in [e.label for e in app.expander]

    table = _table(
        app,
        {"Column", "Min", "Mean", "Median", "Max", "Std dev", "Outliers"},
    )
    rows = {row["Column"]: row for row in table.to_dict(orient="records")}
    assert set(rows) == {"score", "amount"}
    assert rows["score"]["Mean"] == 5.5
    assert rows["score"]["Median"] == 5.5
    assert rows["score"]["Std dev"] == 4.5
    assert rows["score"]["Outliers"] == 1
    assert rows["score"]["Lower bound"] == -3.0
    assert rows["score"]["Upper bound"] == 12.0
    assert rows["amount"]["Outliers"] == 0

    captions = " ".join(caption.value for caption in app.caption)
    assert "Outliers are values outside the interquartile bounds" in captions


def test_categorical_summaries_are_rendered_from_the_backend_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _client = _render(monkeypatch)

    assert "Categorical summaries (1 columns)" in [
        e.label for e in app.expander
    ]
    table = _table(
        app, {"Column", "Distinct values", "Most frequent values"}
    )
    rows = table.to_dict(orient="records")
    assert rows == [
        {
            "Column": "region",
            "Distinct values": 2,
            "Most frequent values": "north (3), south (1)",
        }
    ]


def test_correlation_matrix_is_rendered_with_truncation_notice(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _client = _render(monkeypatch)

    assert "Correlation matrix (2 columns)" in [e.label for e in app.expander]
    table = _table(app, {"Column", "score", "amount"})
    rows = {row["Column"]: row for row in table.to_dict(orient="records")}
    assert rows["score"]["score"] == 1.0
    assert rows["score"]["amount"] == 0.5
    assert rows["amount"]["score"] == 0.5

    captions = " ".join(caption.value for caption in app.caption)
    assert "bounded the matrix to the first 2 numeric columns" in captions
    assert "Blank cells are pairs the backend could not compute" in captions


def test_correlation_table_handles_a_column_literally_named_Column(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report = replace(
        _report(),
        correlation=CorrelationSummary(
            available=True,
            columns=("Column", "amount"),
            truncated=False,
            matrix={
                "Column": {"Column": 1.0, "amount": 0.25},
                "amount": {"Column": 0.25, "amount": 1.0},
            },
        ),
    )

    app, _client = _render(monkeypatch, report)

    assert list(app.exception) == []
    table = _table(app, {"Column (2)", "Column", "amount"})
    rows = {row["Column (2)"]: row for row in table.to_dict(orient="records")}
    assert rows["Column"]["Column"] == 1.0
    assert rows["Column"]["amount"] == 0.25
    assert rows["amount"]["Column"] == 0.25


def test_unavailable_correlation_is_explained_honestly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _client = _render(monkeypatch, _report(correlation_available=False))

    assert list(app.exception) == []
    assert "Correlation matrix (0 columns)" not in [
        e.label for e in app.expander
    ]
    captions = " ".join(caption.value for caption in app.caption)
    assert "Correlation is not available" in captions
    assert not any(
        "score" in table.value.columns and "amount" in table.value.columns
        for table in app.dataframe
    )


def test_quality_warnings_still_render(monkeypatch: pytest.MonkeyPatch) -> None:
    app, _client = _render(monkeypatch)

    assert any("limited to the first 20" in w.value for w in app.warning)


def test_version_table_identifies_versions_and_the_active_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, _client = _render(monkeypatch)

    table = _table(app, {"Version", "Dataset", "Status"})
    rows = table.to_dict(orient="records")
    assert rows[0]["Version"] == "Original dataset"
    assert rows[0]["Dataset"] == DATASET_ID[:8]
    assert rows[0]["Status"] == "Active"
    captions = " ".join(caption.value for caption in app.caption)
    assert "Active file: sales.csv · 4 rows · 3 columns · CSV" in captions


# ---------------------------------------------------------------------------
# Correlation payload validation
# ---------------------------------------------------------------------------


def _quality_payload(matrix: Any = None, *, available: bool = True) -> dict[str, Any]:
    if matrix is None:
        matrix = {
            "score": {"score": 1.0, "amount": 0.5},
            "amount": {"score": 0.5, "amount": 1.0},
        }
    return {
        "dataset_id": DATASET_ID,
        "row_count": 4,
        "column_count": 2,
        "missing": {
            "total_cells": 8,
            "missing_cells": 0,
            "missing_percentage": 0.0,
            "columns_with_missing": 0,
            "complete_columns": 2,
        },
        "duplicates": {"duplicate_rows": 0, "duplicate_percentage": 0.0},
        "columns": [
            {
                "name": "score",
                "data_type": "integer",
                "missing_count": 0,
                "missing_percentage": 0.0,
                "numeric_statistics": None,
                "categorical_statistics": None,
                "outlier_summary": None,
            },
            {
                "name": "amount",
                "data_type": "number",
                "missing_count": 0,
                "missing_percentage": 0.0,
                "numeric_statistics": None,
                "categorical_statistics": None,
                "outlier_summary": None,
            },
        ],
        "correlation": {
            "available": available,
            "columns": ["score", "amount"] if available else [],
            "matrix": matrix,
            "truncated": False,
        },
        "warnings": [],
    }


def test_quality_report_parses_the_correlation_matrix() -> None:
    report = QualityReport.from_payload(_quality_payload())

    assert report.correlation.available is True
    assert report.correlation.columns == ("score", "amount")
    assert report.correlation.matrix["score"]["amount"] == 0.5
    assert report.correlation.matrix["amount"]["score"] == 0.5


def test_quality_report_accepts_a_null_correlation_cell() -> None:
    payload = _quality_payload(
        matrix={
            "score": {"score": 1.0, "amount": None},
            "amount": {"score": None, "amount": 1.0},
        }
    )

    report = QualityReport.from_payload(payload)

    assert report.correlation.matrix["score"]["amount"] is None


def test_quality_report_accepts_an_unavailable_correlation() -> None:
    payload = _quality_payload(matrix={}, available=False)

    report = QualityReport.from_payload(payload)

    assert report.correlation.available is False
    assert report.correlation.matrix == {}


@pytest.mark.parametrize(
    "matrix",
    [
        [],
        {"score": {"score": 1.0}},  # missing row and column
        {"score": {"score": "1.0", "amount": 0.5}, "amount": {"score": 0.5, "amount": 1.0}},
        {"score": {"score": True, "amount": 0.5}, "amount": {"score": 0.5, "amount": 1.0}},
        {"score": {"score": 1.0, "amount": 0.5}, "amount": {"score": 0.5, "other": 1.0}},
        "not-a-matrix",
    ],
)
def test_malformed_correlation_matrix_is_rejected(matrix: Any) -> None:
    with pytest.raises(FrontendError) as excinfo:
        QualityReport.from_payload(_quality_payload(matrix=matrix))

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_unavailable_correlation_with_a_matrix_is_rejected() -> None:
    payload = _quality_payload(
        matrix={
            "score": {"score": 1.0, "amount": 0.5},
            "amount": {"score": 0.5, "amount": 1.0},
        },
        available=False,
    )

    with pytest.raises(FrontendError) as excinfo:
        QualityReport.from_payload(payload)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_correlation_summary_defaults_to_an_empty_matrix() -> None:
    summary = CorrelationSummary(available=False, columns=(), truncated=False)

    assert summary.matrix == {}
