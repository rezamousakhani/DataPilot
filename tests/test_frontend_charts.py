"""Chart eligibility and chart data, tested without Streamlit.

The rules under test are the ones a reader would care about: a chart is drawn
only when the returned rows actually support it, it shows exactly the values
the backend returned, and it never reorders or fills anything.
"""

from __future__ import annotations

from typing import Any

from frontend.api_client import AskAnalysis, AskDateGrouping
from frontend.charts import (
    MAX_BAR_CATEGORIES,
    ChartKind,
    plan_chart,
    result_columns,
)


def _analysis(
    rows: tuple[dict[str, Any], ...] = (),
    *,
    operation: str = "group_by",
    group_by: tuple[str, ...] = (),
    date_grouping: AskDateGrouping | None = None,
    truncated: bool = False,
    result_row_count: int | None = None,
    row_limit: int = 100,
) -> AskAnalysis:
    return AskAnalysis(
        operation=operation,
        columns_used=(),
        group_by=group_by,
        filters_applied=(),
        source_row_count=10,
        matched_row_count=10,
        result_row_count=(
            len(rows) if result_row_count is None else result_row_count
        ),
        rows=rows,
        truncated=truncated,
        row_limit=row_limit,
        evidence=(),
        limitations=(),
        date_grouping=date_grouping,
    )


def _grouped() -> AskAnalysis:
    return _analysis(
        (
            {"region": "north", "sum_amount": 10.5},
            {"region": "south", "sum_amount": 4.0},
        ),
        group_by=("region",),
    )


# ---------------------------------------------------------------------------
# Bar charts from grouped results
# ---------------------------------------------------------------------------


def test_grouped_result_is_charted_with_the_backend_rows() -> None:
    plan = plan_chart(_grouped())

    assert plan.spec is not None
    assert plan.spec.kind is ChartKind.BAR
    assert plan.spec.x_field == "region"
    assert plan.spec.y_field == "sum_amount"
    assert plan.spec.records == (
        {"region": "north", "sum_amount": 10.5},
        {"region": "south", "sum_amount": 4.0},
    )
    assert plan.note is not None


def test_chart_records_never_include_a_third_column() -> None:
    analysis = _analysis(
        (
            {"region": "north", "sum_amount": 10.5, "note": "ignore me"},
            {"region": "south", "sum_amount": 4.0, "note": "ignore me too"},
        ),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is not None
    for record in plan.spec.records:
        assert set(record) == {"region", "sum_amount"}


def test_top_n_keeps_the_ranked_order() -> None:
    analysis = _analysis(
        (
            {"region": "north", "sum_amount": 10.0},
            {"region": "south", "sum_amount": 4.0},
        ),
        operation="top_n",
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is not None
    assert [record["region"] for record in plan.spec.records] == ["north", "south"]


def test_missing_values_result_is_charted_by_column() -> None:
    analysis = _analysis(
        (
            {"column": "region", "missing_count": 0},
            {"column": "amount", "missing_count": 3},
        ),
        operation="missing_values",
    )

    plan = plan_chart(analysis)

    assert plan.spec is not None
    assert plan.spec.x_field == "column"
    assert plan.spec.y_field == "missing_count"
    assert plan.spec.records == (
        {"column": "region", "missing_count": 0},
        {"column": "amount", "missing_count": 3},
    )


def test_missing_values_result_without_a_count_is_not_charted() -> None:
    analysis = _analysis(
        ({"column": "region", "missing_percentage": 0.0},),
        operation="missing_values",
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert plan.note is not None


def test_missing_values_with_repeated_columns_is_not_charted() -> None:
    analysis = _analysis(
        (
            {"column": "region", "missing_count": 1},
            {"column": "region", "missing_count": 2},
        ),
        operation="missing_values",
    )

    plan = plan_chart(analysis)

    assert plan.spec is None


# ---------------------------------------------------------------------------
# Measures are detected from values, never from names
# ---------------------------------------------------------------------------


def test_a_numeric_name_with_text_values_is_not_a_measure() -> None:
    analysis = _analysis(
        ({"region": "north", "total": "10"}, {"region": "south", "total": "4"}),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert plan.note is not None


def test_a_text_name_with_numeric_values_is_a_measure() -> None:
    analysis = _analysis(
        ({"region": "north", "label": 10}, {"region": "south", "label": 4}),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is not None
    assert plan.spec.y_field == "label"


def test_the_first_numeric_measure_wins_in_result_order() -> None:
    analysis = _analysis(
        ({"region": "north", "sum_amount": 10, "average_amount": 5.0},),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is not None
    assert plan.spec.y_field == "sum_amount"


def test_a_schema_kind_contradiction_disqualifies_a_measure() -> None:
    analysis = _analysis(
        ({"region": "north", "total": 10}, {"region": "south", "total": 4}),
        group_by=("region",),
    )

    plan = plan_chart(analysis, {"region": "string", "total": "string"})

    assert plan.spec is None


def test_a_numeric_schema_kind_does_not_rescue_text_values() -> None:
    analysis = _analysis(
        ({"region": "north", "total": "10"}, {"region": "south", "total": "4"}),
        group_by=("region",),
    )

    plan = plan_chart(analysis, {"total": "numeric"})

    assert plan.spec is None


def test_a_boolean_column_is_not_a_measure() -> None:
    analysis = _analysis(
        ({"region": "north", "flag": True}, {"region": "south", "flag": False}),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None


def test_a_non_finite_number_is_not_a_measure() -> None:
    analysis = _analysis(
        ({"region": "north", "total": float("inf")},),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None


def test_a_measure_missing_from_one_row_is_not_charted() -> None:
    analysis = _analysis(
        ({"region": "north", "sum_amount": 10}, {"region": "south"}),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None


def test_a_null_measure_is_not_treated_as_zero() -> None:
    analysis = _analysis(
        ({"region": "north", "sum_amount": None}, {"region": "south", "sum_amount": 4}),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None


# ---------------------------------------------------------------------------
# Shapes that must not be charted
# ---------------------------------------------------------------------------


def test_a_scalar_result_has_no_chart() -> None:
    analysis = _analysis(({"row_count": 3},), operation="count_rows")

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert plan.note is None


def test_an_empty_result_has_no_chart() -> None:
    plan = plan_chart(_analysis((), operation="group_by", group_by=("region",)))

    assert plan.spec is None


def test_a_single_column_result_has_no_chart() -> None:
    analysis = _analysis(({"total": 10}, {"total": 4}), operation="group_by")

    assert plan_chart(analysis).spec is None


def test_a_repeated_group_is_not_charted() -> None:
    analysis = _analysis(
        (
            {"region": "north", "sum_amount": 10},
            {"region": "north", "sum_amount": 4},
        ),
        group_by=("region",),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "repeats a group" in (plan.note or "")


def test_too_many_categories_are_not_charted() -> None:
    rows = tuple(
        {"region": f"g{index}", "sum_amount": index}
        for index in range(MAX_BAR_CATEGORIES + 1)
    )
    analysis = _analysis(rows, group_by=("region",))

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "too many" in (plan.note or "")


def test_the_category_limit_boundary_is_inclusive() -> None:
    rows = tuple(
        {"region": f"g{index}", "sum_amount": index}
        for index in range(MAX_BAR_CATEGORIES)
    )
    analysis = _analysis(rows, group_by=("region",))

    assert plan_chart(analysis).spec is not None


def test_a_truncated_group_by_is_not_charted() -> None:
    analysis = _analysis(
        ({"region": "north", "sum_amount": 10},),
        group_by=("region",),
        truncated=True,
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "truncated" in (plan.note or "")


def test_a_truncated_top_n_is_charted_with_a_note() -> None:
    analysis = _analysis(
        ({"region": "north", "sum_amount": 10},),
        operation="top_n",
        group_by=("region",),
        truncated=True,
    )

    plan = plan_chart(analysis)

    assert plan.spec is not None
    assert "top-N" in (plan.note or "")


def test_a_datetime_group_key_is_not_charted_as_bars() -> None:
    analysis = _analysis(
        (
            {"order_date": "2024-01-01", "sum_amount": 10},
            {"order_date": "2024-02-01", "sum_amount": 4},
        ),
        group_by=("order_date",),
    )

    plan = plan_chart(analysis, {"order_date": "datetime"})

    assert plan.spec is None
    assert "trend" in (plan.note or "")


# ---------------------------------------------------------------------------
# Date series
# ---------------------------------------------------------------------------


def _dated() -> AskAnalysis:
    return _analysis(
        (
            {"order_date_month": "2024-01", "sum_amount": 10.0},
            {"order_date_month": "2024-02", "sum_amount": 14.0},
            {"order_date_month": "2024-03", "sum_amount": 9.0},
        ),
        date_grouping=AskDateGrouping(column="order_date", granularity="month"),
    )


def test_a_chronological_date_series_is_a_line_chart() -> None:
    plan = plan_chart(_dated())

    assert plan.spec is not None
    assert plan.spec.kind is ChartKind.LINE
    assert plan.spec.x_field == "order_date_month"
    assert plan.spec.y_field == "sum_amount"
    assert [record["order_date_month"] for record in plan.spec.records] == [
        "2024-01",
        "2024-02",
        "2024-03",
    ]


def test_a_date_series_out_of_order_is_not_charted() -> None:
    analysis = _analysis(
        (
            {"order_date_month": "2024-03", "sum_amount": 9.0},
            {"order_date_month": "2024-01", "sum_amount": 10.0},
        ),
        date_grouping=AskDateGrouping(column="order_date", granularity="month"),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "chronological" in (plan.note or "")


def test_a_single_period_is_not_a_trend() -> None:
    analysis = _analysis(
        ({"order_date_month": "2024-01", "sum_amount": 10.0},),
        date_grouping=AskDateGrouping(column="order_date", granularity="month"),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "single period" in (plan.note or "")


def test_a_date_series_without_its_alias_is_not_charted() -> None:
    analysis = _analysis(
        (
            {"order_date": "2024-01", "sum_amount": 10.0},
            {"order_date": "2024-02", "sum_amount": 4.0},
        ),
        date_grouping=AskDateGrouping(column="order_date", granularity="month"),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "not present" in (plan.note or "")


def test_a_date_series_with_non_text_periods_is_not_charted() -> None:
    analysis = _analysis(
        (
            {"order_date_month": 1, "sum_amount": 10.0},
            {"order_date_month": 2, "sum_amount": 4.0},
        ),
        date_grouping=AskDateGrouping(column="order_date", granularity="month"),
    )

    plan = plan_chart(analysis)

    assert plan.spec is None
    assert "not dates" in (plan.note or "")


def test_a_truncated_date_series_is_not_charted() -> None:
    analysis = _dated()
    truncated = _analysis(
        analysis.rows,
        date_grouping=analysis.date_grouping,
        truncated=True,
    )

    assert plan_chart(truncated).spec is None


# ---------------------------------------------------------------------------
# Column order and determinism
# ---------------------------------------------------------------------------


def test_result_columns_follow_first_seen_order() -> None:
    rows = (
        {"region": "north", "sum_amount": 10},
        {"sum_amount": 4, "region": "south", "extra": None},
    )

    assert result_columns(rows) == ("region", "sum_amount", "extra")


def test_result_columns_ignore_non_text_keys() -> None:
    assert result_columns(({"a": 1, 2: "x"},)) == ("a",)


def test_chart_planning_is_deterministic() -> None:
    analysis = _grouped()

    first = plan_chart(analysis)
    second = plan_chart(analysis)

    assert first == second
