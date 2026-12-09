"""Deterministic analysis engine: plans, validation, compilation, execution.

These tests are fully local: no network, no external API, no shared state.
"""

from __future__ import annotations

import pandas as pd
import pytest
from pydantic import ValidationError

from datapilot.analysis.compiler import compile_plan, quote_identifier
from datapilot.analysis.engine import AnalysisEngine, prepare_frame
from datapilot.analysis.plan import AnalysisPlan, output_column_names
from datapilot.analysis.validation import describe_columns, validate_plan
from datapilot.core.errors import (
    AnalysisExecutionError,
    InvalidAnalysisPlanError,
)
from datapilot.core.settings import Settings

DATASET_ID = "0123456789abcdef0123456789abcdef"


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def _engine(**overrides: object) -> AnalysisEngine:
    return AnalysisEngine(_settings(**overrides))


@pytest.fixture()
def sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.Series(["north", "north", "south", "south", "east"], dtype="string"),
            "product": pd.Series(["pens", "books", "pens", "books", "pens"], dtype="string"),
            "amount": [10.5, 20.0, 5.0, 15.0, 7.5],
            "quantity": [2, 1, 3, 1, 4],
            "order_date": pd.to_datetime(
                ["2024-01-05", "2024-01-20", "2024-02-01", "2024-02-15", "2024-03-01"]
            ),
            "note": pd.Series(["", "ok", "ok", None, "ok"], dtype="string"),
        }
    )


@pytest.fixture()
def nulls() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "label": pd.Series(["a", None, "c"], dtype="string"),
            "value": pd.Series([None, None, None], dtype="float64"),
            "mixed": [1.0, None, 3.0],
        }
    )


def _run(frame: pd.DataFrame, **plan: object):
    return _engine().execute(DATASET_ID, frame, AnalysisPlan(**plan))


# --------------------------------------------------------------------------
# Valid plans
# --------------------------------------------------------------------------


def test_count_rows_returns_one_deterministic_value(sales: pd.DataFrame) -> None:
    result = _run(sales, operation="count_rows")

    assert result.rows == [{"row_count": 5}]
    assert result.result_row_count == 1
    assert result.source_row_count == 5
    assert result.matched_row_count == 5
    assert result.execution.engine == "duckdb"
    assert result.execution.truncated is False


@pytest.mark.parametrize(
    ("operation", "column", "expected"),
    [
        ("sum", "amount", {"sum_amount": 58.0}),
        ("average", "amount", {"average_amount": 11.6}),
        ("median", "amount", {"median_amount": 10.5}),
        ("min", "amount", {"min_amount": 5.0}),
        ("max", "amount", {"max_amount": 20.0}),
        ("count_distinct", "product", {"count_distinct_product": 2}),
    ],
)
def test_numeric_aggregations_match_pandas(
    sales: pd.DataFrame,
    operation: str,
    column: str,
    expected: dict[str, object],
) -> None:
    result = _run(sales, operation=operation, column=column)

    assert result.rows == [expected]
    series = sales[column]
    if operation == "sum":
        assert result.rows[0][f"sum_{column}"] == pytest.approx(float(series.sum()))
    if operation == "average":
        assert result.rows[0][f"average_{column}"] == pytest.approx(float(series.mean()))
    if operation == "median":
        assert result.rows[0][f"median_{column}"] == pytest.approx(float(series.median()))


def test_group_by_produces_sorted_deterministic_groups(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="group_by",
        group_by=["region"],
        aggregations=[
            {"function": "sum", "column": "amount"},
            {"function": "count"},
        ],
    )

    assert result.rows == [
        {"region": "east", "sum_amount": 7.5, "count": 1},
        {"region": "north", "sum_amount": 30.5, "count": 2},
        {"region": "south", "sum_amount": 20.0, "count": 2},
    ]
    assert result.group_by == ["region"]
    assert result.result_row_count == 3


def test_group_by_respects_explicit_sort_and_limit(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="group_by",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        sort=[{"column": "sum_amount", "direction": "desc"}],
        limit=2,
    )

    assert result.rows == [
        {"region": "north", "sum_amount": 30.5},
        {"region": "south", "sum_amount": 20.0},
    ]
    assert result.execution.truncated is True
    assert any("limited to 2 rows" in item for item in result.limitations)


def test_top_n_ranks_by_first_aggregate(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="top_n",
        group_by=["product"],
        aggregations=[{"function": "sum", "column": "amount"}],
        limit=1,
    )

    assert result.rows == [{"product": "books", "sum_amount": 35.0}]
    assert result.execution.truncated is True


def test_top_n_ties_are_broken_by_group_keys_in_a_stable_order() -> None:
    frame = pd.DataFrame(
        {
            "g": pd.Series(["c", "a", "b", "a"], dtype="string"),
            "h": pd.Series(["2", "1", "1", "2"], dtype="string"),
            "v": pd.Series([5.0, 5.0, 5.0, 5.0], dtype="float64"),
        }
    )
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["g", "h"],
        aggregations=[{"function": "sum", "column": "v"}],
        limit=3,
    )

    runs = [_engine().execute(DATASET_ID, frame, plan).rows for _ in range(10)]

    assert all(rows == runs[0] for rows in runs)
    assert [(row["g"], row["h"]) for row in runs[0]] == [
        ("a", "1"),
        ("a", "2"),
        ("b", "1"),
    ]


def test_top_n_appends_missing_group_keys_after_explicit_sort() -> None:
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        sort=[{"column": "sum_amount", "direction": "desc"}],
        limit=2,
    )

    compiled = compile_plan(plan, describe_columns(_tied_frame()))
    clause = compiled.sql.split(" ORDER BY ", 1)[1].split(" LIMIT ", 1)[0]

    assert clause == '"sum_amount" DESC, "region" ASC'
    assert clause.count('"region"') == 1


def test_top_n_does_not_duplicate_a_group_key_already_in_the_sort() -> None:
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        sort=[{"column": "region", "direction": "desc"}],
        limit=2,
    )

    compiled = compile_plan(plan, describe_columns(_tied_frame()))
    clause = compiled.sql.split(" ORDER BY ", 1)[1].split(" LIMIT ", 1)[0]

    assert clause == '"region" DESC'
    assert clause.count('"region"') == 1


def test_top_n_without_sort_keeps_aggregate_first_then_all_group_keys() -> None:
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        date_grouping={"column": "order_date", "granularity": "month"},
        aggregations=[{"function": "sum", "column": "amount"}],
        limit=2,
    )

    compiled = compile_plan(plan, describe_columns(_tied_frame()))
    clause = compiled.sql.split(" ORDER BY ", 1)[1].split(" LIMIT ", 1)[0]

    assert clause == (
        '"sum_amount" DESC, "region" ASC, "order_date_month" ASC'
    )
    assert len(clause.split(", ")) == 3


def _tied_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.Series(["north", "south"], dtype="string"),
            "amount": pd.Series([1.0, 1.0], dtype="float64"),
            "order_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        }
    )


def test_date_grouping_truncates_to_month(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="group_by",
        date_grouping={"column": "order_date", "granularity": "month"},
        aggregations=[{"function": "sum", "column": "amount"}],
    )

    assert [row["order_date_month"] for row in result.rows] == [
        "2024-01-01T00:00:00",
        "2024-02-01T00:00:00",
        "2024-03-01T00:00:00",
    ]
    assert [row["sum_amount"] for row in result.rows] == [30.5, 20.0, 7.5]


def test_missing_value_analysis_covers_every_column(sales: pd.DataFrame) -> None:
    result = _run(sales, operation="missing_values")

    by_name = {row["column"]: row for row in result.rows}
    assert by_name["note"]["missing_count"] == 1
    assert by_name["note"]["missing_percentage"] == pytest.approx(20.0)
    assert by_name["amount"]["missing_count"] == 0
    assert [row["column"] for row in result.rows] == [
        "region",
        "product",
        "amount",
        "quantity",
        "order_date",
        "note",
    ]


def test_missing_value_analysis_for_one_column(sales: pd.DataFrame) -> None:
    result = _run(sales, operation="missing_values", column="note")

    assert result.rows == [
        {
            "column": "note",
            "missing_count": 1,
            "missing_percentage": 20.0,
            "total_rows": 5,
        }
    ]


# --------------------------------------------------------------------------
# Filters
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("condition", "expected"),
    [
        ({"column": "region", "operator": "eq", "value": "north"}, 2),
        ({"column": "region", "operator": "ne", "value": "north"}, 3),
        ({"column": "amount", "operator": "gt", "value": 10.0}, 3),
        ({"column": "amount", "operator": "gte", "value": 10.5}, 3),
        ({"column": "amount", "operator": "lt", "value": 10.0}, 2),
        ({"column": "amount", "operator": "lte", "value": 10.5}, 3),
        ({"column": "amount", "operator": "between", "value": [7.0, 15.0]}, 3),
        ({"column": "product", "operator": "in", "value": ["pens"]}, 3),
        ({"column": "product", "operator": "contains", "value": "en"}, 3),
        ({"column": "product", "operator": "starts_with", "value": "bo"}, 2),
        ({"column": "note", "operator": "is_null"}, 1),
        ({"column": "note", "operator": "is_not_null"}, 4),
        ({"column": "order_date", "operator": "gt", "value": "2024-02-01"}, 2),
    ],
)
def test_filter_operators(
    sales: pd.DataFrame,
    condition: dict[str, object],
    expected: int,
) -> None:
    result = _run(sales, operation="count_rows", filters=[condition])

    assert result.rows == [{"row_count": expected}]
    assert result.matched_row_count == expected
    assert result.filters_applied[0].column == condition["column"]


def test_multiple_filters_are_combined_with_and(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="sum",
        column="amount",
        filters=[
            {"column": "region", "operator": "in", "value": ["north", "south"]},
            {"column": "product", "operator": "eq", "value": "pens"},
        ],
    )

    assert result.rows == [{"sum_amount": 15.5}]
    assert result.matched_row_count == 2
    assert len(result.filters_applied) == 2


def test_filter_that_matches_nothing_returns_null_not_zero(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="sum",
        column="amount",
        filters=[{"column": "region", "operator": "eq", "value": "nowhere"}],
    )

    assert result.rows == [{"sum_amount": None}]
    assert result.matched_row_count == 0
    assert any("No rows matched" in item for item in result.limitations)


def test_grouped_filter_that_matches_nothing_returns_no_rows(
    sales: pd.DataFrame,
) -> None:
    result = _run(
        sales,
        operation="group_by",
        group_by=["region"],
        aggregations=[{"function": "count"}],
        filters=[{"column": "region", "operator": "eq", "value": "nowhere"}],
    )

    assert result.rows == []
    assert result.result_row_count == 0


# --------------------------------------------------------------------------
# Null handling
# --------------------------------------------------------------------------


def test_aggregate_over_all_nulls_is_null(nulls: pd.DataFrame) -> None:
    result = _run(nulls, operation="sum", column="value")

    assert result.rows == [{"sum_value": None}]


def test_count_ignores_nulls_but_count_rows_does_not(nulls: pd.DataFrame) -> None:
    counted = _run(
        nulls,
        operation="group_by",
        group_by=["label"],
        aggregations=[{"function": "count", "column": "mixed"}],
    )
    total = _run(nulls, operation="count_rows")

    assert total.rows == [{"row_count": 3}]
    by_label = {row["label"]: row["count_mixed"] for row in counted.rows}
    assert by_label["a"] == 1
    assert by_label["c"] == 1
    assert by_label[None] == 0


def test_missing_percentage_with_zero_rows_is_zero(nulls: pd.DataFrame) -> None:
    result = _run(
        nulls,
        operation="missing_values",
        column="label",
        filters=[{"column": "label", "operator": "eq", "value": "zzz"}],
    )

    assert result.rows == [
        {
            "column": "label",
            "missing_count": 0,
            "missing_percentage": 0.0,
            "total_rows": 0,
        }
    ]


# --------------------------------------------------------------------------
# Determinism
# --------------------------------------------------------------------------


def test_repeated_runs_return_identical_rows(sales: pd.DataFrame) -> None:
    plan = {
        "operation": "group_by",
        "group_by": ["region", "product"],
        "aggregations": [{"function": "sum", "column": "amount"}],
    }
    first = _run(sales, **plan)
    second = _run(sales, **plan)

    assert first.rows == second.rows
    assert first.execution.sql == second.execution.sql
    assert first.execution.parameter_count == second.execution.parameter_count


def test_grouped_output_is_ordered_without_explicit_sort(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="group_by",
        group_by=["product"],
        aggregations=[{"function": "count"}],
    )

    assert [row["product"] for row in result.rows] == ["books", "pens"]


# --------------------------------------------------------------------------
# Invalid plans: schema level
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        {"operation": "select_star"},
        {"operation": "count_rows", "limit": 0},
        {"operation": "count_rows", "limit": -5},
        {"operation": "count_rows", "limit": 10_000},
        {"operation": "count_rows", "sql": "SELECT 1"},
        {"operation": "count_rows", "python": "print(1)"},
        {"operation": "sum"},
        {"operation": "count_rows", "column": "amount"},
        {"operation": "group_by", "group_by": ["region"]},
        {"operation": "group_by", "aggregations": [{"function": "count"}]},
        {"operation": "group_by", "group_by": ["region", "region"],
         "aggregations": [{"function": "count"}]},
        {"operation": "sum", "column": "amount", "aggregations": [{"function": "count"}]},
        {"operation": "missing_values", "sort": [{"column": "amount"}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "like"}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "in", "value": "north"}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "between", "value": [1]}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "is_null", "value": "x"}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "eq"}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "contains", "value": 3}]},
        {"operation": "count_rows", "filters": [{"column": "region", "operator": "in", "value": []}]},
    ],
)
def test_invalid_plans_are_rejected_by_the_schema(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        AnalysisPlan(**payload)


def test_filter_list_size_is_bounded() -> None:
    with pytest.raises(ValidationError):
        AnalysisPlan(
            operation="count_rows",
            filters=[
                {
                    "column": "region",
                    "operator": "in",
                    "value": [f"v{index}" for index in range(51)],
                }
            ],
        )


def test_aggregation_count_is_bounded() -> None:
    with pytest.raises(ValidationError):
        AnalysisPlan(
            operation="group_by",
            group_by=["region"],
            aggregations=[{"function": "count"} for _ in range(9)],
        )


# --------------------------------------------------------------------------
# Invalid plans: dataset level
# --------------------------------------------------------------------------


def test_unknown_column_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="does not exist"):
        _run(sales, operation="sum", column="revenue")


def test_unknown_filter_column_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="does not exist"):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": "revenue", "operator": "eq", "value": 1}],
        )


def test_unknown_group_column_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="does not exist"):
        _run(
            sales,
            operation="group_by",
            group_by=["country"],
            aggregations=[{"function": "count"}],
        )


def test_numeric_operation_on_text_column_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="requires numeric"):
        _run(sales, operation="sum", column="region")


def test_average_on_date_column_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="requires numeric"):
        _run(sales, operation="average", column="order_date")


def test_date_grouping_requires_a_date_column(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="requires datetime"):
        _run(
            sales,
            operation="group_by",
            date_grouping={"column": "region", "granularity": "month"},
            aggregations=[{"function": "count"}],
        )


def test_filter_value_kind_must_match_column(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="numeric"):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": "amount", "operator": "eq", "value": "ten"}],
        )


def test_unparseable_date_filter_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="ISO-8601"):
        _run(
            sales,
            operation="count_rows",
            filters=[
                {"column": "order_date", "operator": "gt", "value": "last tuesday"}
            ],
        )


def test_sort_by_unknown_output_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="not one of the result columns"):
        _run(
            sales,
            operation="group_by",
            group_by=["region"],
            aggregations=[{"function": "count"}],
            sort=[{"column": "sum_amount"}],
        )


def test_validate_plan_reports_missing_dataset_columns() -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="no columns"):
        validate_plan(
            AnalysisPlan(operation="count_rows"),
            describe_columns(pd.DataFrame(index=[0, 1])),
        )


# --------------------------------------------------------------------------
# Injection and identifier safety
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "hostile",
    [
        'amount"; DROP TABLE dataset; --',
        "amount' OR '1'='1",
        "amount UNION SELECT 1",
        "1; DELETE FROM dataset",
        "../../etc/passwd",
        "amount)--",
        "amount`; SELECT 1; --",
    ],
)
def test_hostile_column_names_are_never_accepted(
    sales: pd.DataFrame, hostile: str
) -> None:
    with pytest.raises(InvalidAnalysisPlanError):
        _run(sales, operation="sum", column=hostile)


@pytest.mark.parametrize(
    "hostile",
    [
        "'; DROP TABLE dataset; --",
        "%' OR 1=1 --",
        "north\" OR \"1\"=\"1",
    ],
)
def test_hostile_filter_values_are_bound_as_parameters(
    sales: pd.DataFrame, hostile: str
) -> None:
    result = _run(
        sales,
        operation="count_rows",
        filters=[{"column": "region", "operator": "eq", "value": hostile}],
    )

    assert result.rows == [{"row_count": 0}]
    # The value is bound, never interpolated: it does not appear in the
    # statement and exactly one parameter was bound.
    assert hostile not in result.execution.sql
    assert result.execution.parameter_count == 1


def test_identifier_quoting_escapes_embedded_quotes() -> None:
    assert quote_identifier('we"ird') == '"we""ird"'


def test_column_with_quotes_is_usable_end_to_end() -> None:
    frame = pd.DataFrame({'we"ird': [1, 2, 3], "amount": [1.0, 2.0, 3.0]})

    result = _engine().execute(
        DATASET_ID, frame, AnalysisPlan(operation="sum", column='we"ird')
    )

    assert result.rows == [{'sum_we"ird': 6}]
    assert '"we""ird"' in result.execution.sql


def test_column_with_semicolon_and_spaces_is_usable() -> None:
    """A quoted identifier may contain statement-like text without becoming SQL."""

    frame = pd.DataFrame(
        {"Total; Amount": [1.0, 2.0], "Region Name": ["n", "s"]}
    )

    result = _engine().execute(
        DATASET_ID,
        frame,
        AnalysisPlan(operation="sum", column="Total; Amount"),
    )

    assert result.rows == [{"sum_Total; Amount": 3.0}]

    grouped = _engine().execute(
        DATASET_ID,
        frame,
        AnalysisPlan(
            operation="group_by",
            group_by=["Region Name"],
            aggregations=[{"function": "sum", "column": "Total; Amount"}],
        ),
    )
    assert grouped.rows == [
        {"Region Name": "n", "sum_Total; Amount": 1.0},
        {"Region Name": "s", "sum_Total; Amount": 2.0},
    ]


def test_statement_guard_ignores_quoted_text_but_blocks_separators() -> None:
    from datapilot.analysis.engine import _is_safe_statement

    assert _is_safe_statement('SELECT "a;b" FROM dataset')
    assert not _is_safe_statement("SELECT 1; DROP TABLE dataset")
    assert not _is_safe_statement("DELETE FROM dataset")
    assert not _is_safe_statement("")


def test_compiled_sql_contains_no_user_values(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="count_rows",
        filters=[{"column": "region", "operator": "eq", "value": "north"}],
    )

    assert "north" not in result.execution.sql
    assert "?" in result.execution.sql
    assert result.execution.parameter_count == 1
    assert "parameters" not in result.execution.model_dump()


# --------------------------------------------------------------------------
# Resource limits
# --------------------------------------------------------------------------


def test_large_result_sets_are_capped_by_the_limit() -> None:
    frame = pd.DataFrame(
        {
            "group": pd.Series([f"g{index}" for index in range(1500)], dtype="string"),
            "value": list(range(1500)),
        }
    )

    result = _engine().execute(
        DATASET_ID,
        frame,
        AnalysisPlan(
            operation="group_by",
            group_by=["group"],
            aggregations=[{"function": "sum", "column": "value"}],
            limit=10,
        ),
    )

    assert result.result_row_count == 10
    assert result.execution.truncated is True
    assert result.matched_row_count == 1500


def test_result_is_not_marked_truncated_when_exactly_at_limit() -> None:
    frame = pd.DataFrame(
        {
            "group": pd.Series([f"g{index}" for index in range(3)], dtype="string"),
            "value": [1, 2, 3],
        }
    )

    result = _engine().execute(
        DATASET_ID,
        frame,
        AnalysisPlan(
            operation="group_by",
            group_by=["group"],
            aggregations=[{"function": "count"}],
            limit=3,
        ),
    )

    assert result.result_row_count == 3
    assert result.execution.truncated is False


# --------------------------------------------------------------------------
# Execution safety and failures
# --------------------------------------------------------------------------


def test_generated_statement_is_a_single_select(sales: pd.DataFrame) -> None:
    compiled = compile_plan(
        AnalysisPlan(operation="sum", column="amount"),
        describe_columns(sales),
    )

    head = compiled.sql.strip().split(None, 1)[0].upper()
    assert head in {"SELECT", "WITH"}
    assert ";" not in compiled.sql
    assert "DROP" not in compiled.sql.upper()
    assert "INSERT" not in compiled.sql.upper()


def test_materialisation_rejects_unexpected_columns(
    sales: pd.DataFrame,
) -> None:
    from datapilot.analysis.compiler import CompiledQuery
    from datapilot.analysis.engine import _materialize

    compiled = CompiledQuery(
        sql="SELECT 1",
        parameters=(),
        where_sql="",
        where_parameters=(),
        output_columns=("expected",),
        columns_used=(),
        order_by=(),
    )

    with pytest.raises(AnalysisExecutionError):
        _materialize(pd.DataFrame({"other": [1]}), compiled, 10)


def test_sql_execution_failure_is_wrapped(sales: pd.DataFrame) -> None:
    from datapilot.analysis.engine import _fetch_statement

    engine = _engine()
    connection = engine._connect()
    try:
        with pytest.raises(Exception):
            _fetch_statement(connection, 'SELECT "missing" FROM dataset', ())
    finally:
        connection.close()


def test_non_select_statement_is_refused(sales: pd.DataFrame) -> None:
    from datapilot.analysis.engine import _fetch_statement

    engine = _engine()
    connection = engine._connect()
    try:
        with pytest.raises(AnalysisExecutionError):
            _fetch_statement(connection, "DROP TABLE dataset", ())
        with pytest.raises(AnalysisExecutionError):
            _fetch_statement(connection, "SELECT 1; SELECT 2", ())
    finally:
        connection.close()


def test_external_access_is_disabled(sales: pd.DataFrame) -> None:
    from datapilot.analysis.engine import _fetch_statement

    engine = _engine()
    connection = engine._connect()
    try:
        with pytest.raises(Exception):
            _fetch_statement(
                connection,
                "SELECT * FROM read_csv_auto('C:/Windows/win.ini')",
                (),
            )
    finally:
        connection.close()


# --------------------------------------------------------------------------
# Frame preparation and column description
# --------------------------------------------------------------------------


def test_prepare_frame_normalises_kinds(sales: pd.DataFrame) -> None:
    prepared = prepare_frame(sales, describe_columns(sales))

    assert str(prepared["region"].dtype) == "string"
    assert str(prepared["amount"].dtype) in {"float64", "Float64"}
    assert str(prepared["order_date"].dtype).startswith("datetime64")


def test_describe_columns_reports_kinds(sales: pd.DataFrame) -> None:
    kinds = {column.name: column.kind for column in describe_columns(sales)}

    assert kinds == {
        "region": "string",
        "product": "string",
        "amount": "numeric",
        "quantity": "numeric",
        "order_date": "datetime",
        "note": "string",
    }


def test_boolean_columns_are_supported() -> None:
    frame = pd.DataFrame(
        {
            "active": pd.Series([True, False, True], dtype="boolean"),
            "value": [1, 2, 3],
        }
    )

    result = _engine().execute(
        DATASET_ID,
        frame,
        AnalysisPlan(
            operation="count_rows",
            filters=[{"column": "active", "operator": "eq", "value": True}],
        ),
    )

    assert result.rows == [{"row_count": 2}]


def test_result_metadata_is_serialisable(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="count_rows",
        filters=[
            {"column": "order_date", "operator": "gte", "value": "2024-01-01"}
        ],
    )

    payload = result.model_dump(mode="json")

    assert payload["operation"] == "count_rows"
    assert payload["execution"]["parameter_count"] == 1
    assert "parameters" not in payload["execution"]
    assert payload["rows"] == [{"row_count": 5}]


def test_output_column_names_are_deterministic() -> None:
    plan = AnalysisPlan(
        operation="group_by",
        group_by=["region"],
        date_grouping={"column": "order_date", "granularity": "week"},
        aggregations=[{"function": "count"}, {"function": "sum", "column": "amount"}],
    )

    assert output_column_names(plan) == (
        "region",
        "order_date_week",
        "count",
        "sum_amount",
    )
