"""Results presentation: table, chart, metadata, and empty/failure surfaces.

Driven through Streamlit's real ``AppTest``. The chart's own payload is decoded
from the element's Arrow data, so these tests assert what the chart would draw
rather than that a function was called.
"""

from __future__ import annotations

import json
from typing import Any

import pyarrow as pa
from streamlit.testing.v1 import AppTest

from frontend.api_client import (
    AskAggregation,
    AskAnalysis,
    AskAnswer,
    AskDateGrouping,
    AskExplanation,
    AskFilter,
    AskPlanSummary,
    AskSort,
    DatasetColumnSchema,
    DatasetSchema,
)

SCRIPT = (
    "import streamlit as st\n"
    "from frontend.results import render_result\n"
    "render_result(\n"
    "    st.session_state['t.answer'],\n"
    "    question=st.session_state.get('t.question'),\n"
    "    schema=st.session_state.get('t.schema'),\n"
    ")\n"
)


def _analysis(
    rows: tuple[dict[str, Any], ...] = (),
    *,
    operation: str = "group_by",
    group_by: tuple[str, ...] = (),
    date_grouping: AskDateGrouping | None = None,
    filters: tuple[AskFilter, ...] = (),
    truncated: bool = False,
    row_limit: int = 100,
) -> AskAnalysis:
    return AskAnalysis(
        operation=operation,
        columns_used=(),
        group_by=group_by,
        filters_applied=filters,
        source_row_count=10,
        matched_row_count=10,
        result_row_count=len(rows),
        rows=rows,
        truncated=truncated,
        row_limit=row_limit,
        evidence=("Computed by the analysis engine.",),
        limitations=("Results describe the stored snapshot.",),
        date_grouping=date_grouping,
    )


def _plan(
    *,
    operation: str = "group_by",
    aggregations: tuple[AskAggregation, ...] = (
        AskAggregation(function="sum", column="amount"),
    ),
    group_by: tuple[str, ...] = ("region",),
    filters: tuple[AskFilter, ...] = (),
    sort: tuple[AskSort, ...] = (),
    limit: int = 100,
) -> AskPlanSummary:
    return AskPlanSummary(
        operation=operation,
        column=None,
        aggregations=aggregations,
        group_by=group_by,
        date_grouping=None,
        filters=filters,
        sort=sort,
        limit=limit,
    )


def _answer(
    analysis: AskAnalysis,
    *,
    source: str = "ai_assisted",
    plan: AskPlanSummary | None = None,
) -> AskAnswer:
    return AskAnswer(
        status="answered",
        analysis=analysis,
        explanation=AskExplanation(
            text="The verified result is shown below.",
            source=source,
            verified=True,
        ),
        plan=plan,
    )


def _schema(kinds: dict[str, str]) -> DatasetSchema:
    return DatasetSchema(
        dataset_id="a" * 32,
        row_count=10,
        columns=tuple(
            DatasetColumnSchema(name=name, kind=kind)
            for name, kind in kinds.items()
        ),
    )


def _render(
    answer: AskAnswer,
    *,
    question: str | None = None,
    schema: DatasetSchema | None = None,
) -> AppTest:
    app = AppTest.from_string(SCRIPT)
    app.session_state["t.answer"] = answer
    app.session_state["t.question"] = question
    app.session_state["t.schema"] = schema
    return app.run()


def _charts(app: AppTest) -> list[Any]:
    return list(app.get("vega_lite_chart"))


def _spec(chart: Any) -> dict[str, Any]:
    return json.loads(chart.proto.spec)


def _mark_type(chart: Any) -> str:
    """The chart's mark type. ``line_chart`` layers its line and points."""

    spec = _spec(chart)
    if "mark" in spec:
        return spec["mark"]["type"]
    return spec["layer"][0]["mark"]["type"]


def _encoding(chart: Any) -> dict[str, Any]:
    spec = _spec(chart)
    if "encoding" in spec:
        return spec["encoding"]
    return spec["layer"][0]["encoding"]


def _chart_rows(chart: Any) -> dict[str, list[Any]]:
    """Decode the Arrow table the chart element would actually draw."""

    raw = chart.proto.datasets[0].data.data
    return pa.ipc.open_stream(raw).read_all().to_pydict()


def _captions(app: AppTest) -> str:
    return " ".join(caption.value for caption in app.caption)


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------


def test_table_renders_the_backend_rows_in_column_order() -> None:
    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": 10.5},
                {"region": "south", "sum_amount": 4.0},
            ),
            group_by=("region",),
        )
    )

    app = _render(answer)

    assert list(app.exception) == []
    assert len(app.dataframe) == 1
    frame = app.dataframe[0].value
    assert list(frame.columns) == ["region", "sum_amount"]
    assert frame["region"].tolist() == ["north", "south"]
    assert frame["sum_amount"].tolist() == [10.5, 4.0]


def test_a_row_with_an_extra_column_is_still_rendered() -> None:
    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": 10.5},
                {"region": "south", "sum_amount": 4.0, "note": "late column"},
            ),
            group_by=("region",),
        )
    )

    app = _render(answer)

    assert list(app.exception) == []
    assert list(app.dataframe[0].value.columns) == [
        "region",
        "sum_amount",
        "note",
    ]


def test_long_text_and_a_wide_table_do_not_break_the_page() -> None:
    wide = {
        f"column_{index}": "x" * 600 if index == 0 else index
        for index in range(12)
    }
    answer = _answer(_analysis((wide,), group_by=("column_0",)))

    app = _render(answer)

    assert list(app.exception) == []
    assert len(app.dataframe) == 1
    assert app.dataframe[0].value.shape == (1, 12)


def test_missing_values_are_left_blank_and_explained() -> None:
    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": None},
                {"region": "south", "sum_amount": 4.0},
            ),
            group_by=("region",),
        )
    )

    app = _render(answer)

    assert list(app.exception) == []
    assert "Blank cells are missing values" in _captions(app)
    assert app.dataframe[0].value["sum_amount"].isna().tolist() == [True, False]


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------


def test_grouped_result_draws_a_bar_chart_of_the_same_rows() -> None:
    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": 10.5},
                {"region": "south", "sum_amount": 4.0},
            ),
            group_by=("region",),
        )
    )

    app = _render(answer)

    charts = _charts(app)
    assert len(charts) == 1
    assert _mark_type(charts[0]) == "bar"
    assert _encoding(charts[0])["x"]["field"] == "region"
    assert _encoding(charts[0])["y"]["field"] == "sum_amount"
    assert _chart_rows(charts[0]) == {
        "region": ["north", "south"],
        "sum_amount": [10.5, 4.0],
    }


def test_chart_data_is_exactly_the_returned_rows() -> None:
    """No rounding, no zero-filling, no extra category."""

    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": 0.1},
                {"region": "south", "sum_amount": 0.2},
                {"region": "east", "sum_amount": 0.30000000000000004},
            ),
            group_by=("region",),
        )
    )

    app = _render(answer)

    assert _chart_rows(_charts(app)[0]) == {
        "region": ["north", "south", "east"],
        "sum_amount": [0.1, 0.2, 0.30000000000000004],
    }


def test_date_series_draws_a_line_chart() -> None:
    answer = _answer(
        _analysis(
            (
                {"order_date_month": "2024-01", "sum_amount": 10.0},
                {"order_date_month": "2024-02", "sum_amount": 14.0},
            ),
            date_grouping=AskDateGrouping(column="order_date", granularity="month"),
        )
    )

    app = _render(answer)

    charts = _charts(app)
    assert len(charts) == 1
    assert _mark_type(charts[0]) == "line"
    assert _encoding(charts[0])["x"]["field"] == "order_date_month"
    assert _chart_rows(charts[0]) == {
        "order_date_month": ["2024-01", "2024-02"],
        "sum_amount": [10.0, 14.0],
    }


def test_a_scalar_result_draws_no_chart() -> None:
    answer = _answer(_analysis(({"row_count": 3},), operation="count_rows"))

    app = _render(answer)

    assert len(_charts(app)) == 0
    assert len(app.dataframe) == 1


def test_a_schema_contradiction_suppresses_the_chart() -> None:
    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": 10.5},
                {"region": "south", "sum_amount": 4.0},
            ),
            group_by=("region",),
        )
    )

    app = _render(answer, schema=_schema({"region": "string", "sum_amount": "string"}))

    assert len(_charts(app)) == 0
    assert "No numeric measure" in _captions(app)


def test_too_many_categories_are_explained_instead_of_charted() -> None:
    rows = tuple(
        {"region": f"g{index}", "sum_amount": index} for index in range(31)
    )
    answer = _answer(_analysis(rows, group_by=("region",)))

    app = _render(answer)

    assert len(_charts(app)) == 0
    assert "too many" in _captions(app)


# ---------------------------------------------------------------------------
# Empty, truncated, and refused results
# ---------------------------------------------------------------------------


def test_an_empty_result_shows_a_message_and_no_table() -> None:
    answer = _answer(_analysis((), operation="group_by", group_by=("region",)))

    app = _render(answer)

    assert list(app.exception) == []
    assert any("no rows" in info.value.lower() for info in app.info)
    assert len(app.dataframe) == 0
    assert len(_charts(app)) == 0


def test_a_truncated_group_by_is_disclosed_and_not_charted() -> None:
    answer = _answer(
        _analysis(
            ({"region": "north", "sum_amount": 10.0},),
            group_by=("region",),
            truncated=True,
        )
    )

    app = _render(answer)

    assert "Showing the first 100 result rows" in _captions(app)
    assert len(_charts(app)) == 0
    assert "truncated" in _captions(app)


def test_a_truncated_top_n_is_charted_with_a_note() -> None:
    answer = _answer(
        _analysis(
            ({"region": "north", "sum_amount": 10.0},),
            operation="top_n",
            group_by=("region",),
            truncated=True,
        )
    )

    app = _render(answer)

    assert len(_charts(app)) == 1
    assert "top-N" in _captions(app)


def test_an_unsupported_answer_is_a_warning_with_no_table() -> None:
    app = _render(AskAnswer(status="unsupported", reason_code="ambiguous_question"))

    assert list(app.exception) == []
    assert "ambiguous" in " ".join(item.value for item in app.warning).lower()
    assert len(app.dataframe) == 0
    assert len(_charts(app)) == 0


# ---------------------------------------------------------------------------
# Metadata and explanation source
# ---------------------------------------------------------------------------


def test_plan_metadata_is_displayed() -> None:
    answer = _answer(
        _analysis(
            (
                {"region": "north", "sum_amount": 10.5},
                {"region": "south", "sum_amount": 4.0},
            ),
            group_by=("region",),
            filters=(AskFilter(column="region", operator="equals"),),
        ),
        plan=_plan(
            filters=(AskFilter(column="region", operator="equals"),),
            sort=(AskSort(column="sum_amount", direction="desc"),),
        ),
    )

    app = _render(answer)

    captions = _captions(app)
    assert "Grouped by: region" in captions
    assert "Aggregations: sum of amount" in captions
    assert "Filters: region equals" in captions
    assert "Sorted by: sum_amount desc" in captions


def test_a_plan_without_aggregations_is_still_rendered() -> None:
    answer = _answer(
        _analysis(({"row_count": 3},), operation="count_rows"),
        plan=_plan(operation="count_rows", aggregations=(), group_by=()),
    )

    app = _render(answer)

    assert list(app.exception) == []
    assert "Aggregations:" not in _captions(app)


def test_the_question_is_shown_with_its_answer() -> None:
    answer = _answer(_analysis(({"row_count": 3},), operation="count_rows"))

    app = _render(answer, question="how many rows?")

    assert "Question: how many rows?" in _captions(app)


def test_each_explanation_source_has_its_own_caption() -> None:
    assisted = _render(_answer(_analysis(({"row_count": 3},)), source="ai_assisted"))
    fallback = _render(
        _answer(_analysis(({"row_count": 3},)), source="deterministic_fallback")
    )

    assert "written by the AI" in _captions(assisted)
    assert "deterministically" in _captions(fallback)
    assert "written by the AI" not in _captions(fallback)


def test_the_operation_metric_is_shown() -> None:
    answer = _answer(
        _analysis(({"row_count": 3},), operation="count_rows"),
    )

    app = _render(answer)

    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Operation"] == "count_rows"
    assert metrics["Matched rows"] == "10"
    assert metrics["Result rows"] == "1"
