"""CSV export helpers and the result download surface.

The helpers are pure: they serialise rows the backend already returned and
never re-run an analysis. The view tests assert the download button appears
only when there are rows to download.
"""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import export
from frontend.api_client import (
    AnalysisExecution,
    AskAnalysis,
    AskAnswer,
    AskExplanation,
    DatasetColumnSchema,
    DatasetSchema,
    DeterministicAnalysis,
)

RESULT_SCRIPT = (
    "import streamlit as st\n"
    "from frontend.results import render_result\n"
    "render_result(\n"
    "    st.session_state['t.answer'],\n"
    "    question=st.session_state.get('t.question'),\n"
    "    schema=st.session_state.get('t.schema'),\n"
    "    dataset_filename=st.session_state.get('t.filename'),\n"
    ")\n"
)

DEMO_SCRIPT = (
    "import streamlit as st\n"
    "from frontend.results import render_deterministic_result\n"
    "render_deterministic_result(\n"
    "    st.session_state['t.result'],\n"
    "    question=st.session_state.get('t.question'),\n"
    "    plan=st.session_state.get('t.plan'),\n"
    "    schema=st.session_state.get('t.schema'),\n"
    "    dataset_filename=st.session_state.get('t.filename'),\n"
    ")\n"
)


# ---------------------------------------------------------------------------
# Filename helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "fallback", "expected"),
    [
        ("sales.csv", "fallback", "sales.csv"),
        ("../../etc/passwd", "fallback", "passwd"),
        ("C:\\Users\\me\\report.xlsx", "fallback", "report.xlsx"),
        ('bad"name;?.csv', "fallback", "bad_name__.csv"),
        ("  spaced name  .csv", "fallback", "spaced_name__.csv"),
        ("", "fallback", "fallback"),
        (None, "fallback", "fallback"),
        ("...", "fallback", "fallback"),
        ("a" * 300 + ".csv", "fallback", "a" * 120),
    ],
)
def test_sanitize_filename(raw: object, fallback: str, expected: str) -> None:
    assert export.sanitize_filename(raw, fallback=fallback) == expected


def test_result_filename_uses_the_dataset_stem() -> None:
    assert export.result_csv_filename("retail_sales.csv") == "retail_sales-analysis.csv"
    assert export.result_csv_filename("report.xlsx") == "report-analysis.csv"
    assert export.result_csv_filename(None) == "analysis-result.csv"
    assert export.result_csv_filename("../../evil.csv") == "evil-analysis.csv"
    assert export.result_csv_filename("") == "analysis-result.csv"


def test_dataset_download_filename_falls_back_safely() -> None:
    assert export.dataset_download_filename("retail_sales.csv", "csv") == "retail_sales.csv"
    assert export.dataset_download_filename("retail_sales.csv", "xlsx") == "retail_sales.xlsx"
    assert export.dataset_download_filename(None, "xlsx") == "dataset.xlsx"
    assert export.dataset_download_filename("../../x.csv", "csv") == "x.csv"


# ---------------------------------------------------------------------------
# CSV serialisation
# ---------------------------------------------------------------------------


def test_rows_csv_preserves_column_order_values_and_missing_cells() -> None:
    columns = ["region", "amount", "returned", "note"]
    rows = [
        {"note": "a,b", "returned": True, "amount": 10.5, "region": "north"},
        {"region": "south", "amount": 5, "returned": False, "note": None},
    ]

    data = export.rows_csv_bytes(columns, rows)

    assert data.decode("utf-8") == (
        "region,amount,returned,note\n"
        'north,10.5,true,"a,b"\n'
        "south,5,false,\n"
    )


def test_rows_csv_handles_quotes_newlines_and_unicode() -> None:
    data = export.rows_csv_bytes(
        ["label"],
        [{"label": 'say "hi"\nnext'}, {"label": "café"}],
    )

    assert data.decode("utf-8") == 'label\n"say ""hi""\nnext"\ncafé\n'


def test_rows_csv_returns_empty_bytes_for_no_rows() -> None:
    assert export.rows_csv_bytes(["a", "b"], []) == b""


def test_rows_csv_derives_columns_when_none_are_given() -> None:
    data = export.rows_csv_bytes([], [{"a": 1, "b": 2}])
    assert data == b"a,b\n1,2\n"


def test_analysis_csv_uses_the_returned_rows() -> None:
    analysis = AskAnalysis(
        operation="group_by",
        columns_used=("region",),
        group_by=("region",),
        filters_applied=(),
        source_row_count=10,
        matched_row_count=10,
        result_row_count=2,
        rows=(
            {"region": "north", "sum_amount": 12.5},
            {"region": "south", "sum_amount": 7.0},
        ),
        truncated=False,
        row_limit=100,
        evidence=(),
        limitations=(),
    )

    assert export.analysis_csv_bytes(analysis) == (
        b"region,sum_amount\nnorth,12.5\nsouth,7.0\n"
    )


def test_analysis_csv_is_empty_without_rows() -> None:
    analysis = AskAnalysis(
        operation="count_rows",
        columns_used=(),
        group_by=(),
        filters_applied=(),
        source_row_count=0,
        matched_row_count=0,
        result_row_count=0,
        rows=(),
        truncated=False,
        row_limit=100,
        evidence=(),
        limitations=(),
    )

    assert export.analysis_csv_bytes(analysis) == b""


# ---------------------------------------------------------------------------
# Result view download button
# ---------------------------------------------------------------------------


def _analysis(rows: tuple[dict[str, Any], ...]) -> AskAnalysis:
    return AskAnalysis(
        operation="group_by",
        columns_used=("region", "amount"),
        group_by=("region",),
        filters_applied=(),
        source_row_count=4,
        matched_row_count=4,
        result_row_count=len(rows),
        rows=rows,
        truncated=False,
        row_limit=100,
        evidence=("Computed by the analysis engine.",),
        limitations=("Results describe the stored snapshot.",),
    )


def _answer(rows: tuple[dict[str, Any], ...]) -> AskAnswer:
    return AskAnswer(
        status="answered",
        analysis=_analysis(rows),
        explanation=AskExplanation(
            text="The verified result is shown below.",
            source="ai_assisted",
            verified=True,
        ),
    )


def test_answered_result_offers_a_csv_download() -> None:
    app = AppTest.from_string(RESULT_SCRIPT)
    app.session_state["t.answer"] = _answer(({"region": "north", "sum_amount": 12.5},))
    app.session_state["t.filename"] = "retail_sales.csv"
    app.run()

    assert list(app.exception) == []
    downloads = app.get("download_button")
    assert len(downloads) == 1
    assert downloads[0].proto.label == "Download result as CSV"
    assert downloads[0].proto.url.endswith(".csv")


def test_empty_result_does_not_offer_a_download() -> None:
    app = AppTest.from_string(RESULT_SCRIPT)
    app.session_state["t.answer"] = _answer(())
    app.run()

    assert list(app.exception) == []
    assert len(app.get("download_button")) == 0
    assert any("no rows" in info.value for info in app.info)


# ---------------------------------------------------------------------------
# Deterministic demo rendering
# ---------------------------------------------------------------------------


def _demo() -> DeterministicAnalysis:
    analysis = AskAnalysis(
        operation="group_by",
        columns_used=("region", "amount"),
        group_by=("region",),
        filters_applied=(),
        source_row_count=4,
        matched_row_count=4,
        result_row_count=2,
        rows=(
            {"region": "north", "sum_amount": 12.5},
            {"region": "south", "sum_amount": 7.0},
        ),
        truncated=False,
        row_limit=10,
        evidence=("Computed by the analysis engine.",),
        limitations=("Results describe the stored snapshot.",),
    )
    execution = AnalysisExecution(
        engine="duckdb",
        duration_ms=3.2,
        sql='SELECT "region", SUM("amount") AS "sum_amount" FROM dataset GROUP BY "region"',
        parameter_count=0,
        row_limit=10,
        truncated=False,
    )
    return DeterministicAnalysis(
        dataset_id="a" * 32, analysis=analysis, execution=execution
    )


def test_deterministic_demo_is_labelled_and_inspectable() -> None:
    app = AppTest.from_string(DEMO_SCRIPT)
    app.session_state["t.result"] = _demo()
    app.session_state["t.question"] = "What is the total amount by region?"
    app.session_state["t.plan"] = {
        "operation": "group_by",
        "group_by": ["region"],
        "aggregations": [{"function": "sum", "column": "amount"}],
    }
    app.session_state["t.schema"] = DatasetSchema(
        dataset_id="a" * 32,
        row_count=4,
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="amount", kind="numeric"),
        ),
    )
    app.session_state["t.filename"] = "retail_sales.csv"
    app.run()

    assert list(app.exception) == []
    subheaders = [subheader.value for subheader in app.subheader]
    assert "Deterministic demo result" in subheaders
    assert "Verified result" in subheaders
    assert "Answer" not in subheaders

    infos = " ".join(info.value for info in app.info)
    assert "Deterministic Demo" in infos
    assert "No language model" in infos

    captions = " ".join(caption.value for caption in app.caption)
    assert "Question: What is the total amount by region?" in captions
    assert "no AI explanation is attached" in infos

    # The plan and generated SQL are available for inspection.
    json_elements = app.get("json")
    assert len(json_elements) == 1
    codes = " ".join(code.value for code in app.code)
    assert "SELECT" in codes
    assert "SUM" in codes

    # The same verified rows can be downloaded.
    assert len(app.get("download_button")) == 1
