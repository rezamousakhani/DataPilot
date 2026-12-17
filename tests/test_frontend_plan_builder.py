"""Pure deterministic Plan Builder payload construction."""

from __future__ import annotations

import pytest

from frontend import plan_builder
from frontend.api_client import DatasetColumnSchema, DatasetSchema


def _schema() -> DatasetSchema:
    return DatasetSchema(
        dataset_id="a" * 32,
        row_count=3,
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="amount", kind="numeric"),
            DatasetColumnSchema(name="order_date", kind="datetime"),
            DatasetColumnSchema(name="returned", kind="boolean"),
        ),
    )


def test_count_rows_can_include_one_typed_filter() -> None:
    plan = plan_builder.build_plan(
        _schema(),
        operation="count_rows",
        filter_column="returned",
        filter_operator="eq",
        filter_value=True,
    )

    assert plan == {
        "operation": "count_rows",
        "filters": [{"column": "returned", "operator": "eq", "value": True}],
    }


def test_scalar_numeric_operation_uses_a_numeric_column() -> None:
    plan = plan_builder.build_plan(
        _schema(),
        operation="sum",
        column="amount",
        filter_column="amount",
        filter_operator="gt",
        filter_value=10.0,
    )

    assert plan == {
        "operation": "sum",
        "column": "amount",
        "filters": [{"column": "amount", "operator": "gt", "value": 10.0}],
    }


def test_grouped_date_plan_uses_date_grouping_and_count() -> None:
    plan = plan_builder.build_plan(
        _schema(),
        operation="group_by",
        date_column="order_date",
        date_granularity="month",
        aggregation="count",
        limit=12,
    )

    assert plan == {
        "operation": "group_by",
        "date_grouping": {"column": "order_date", "granularity": "month"},
        "aggregations": [{"function": "count", "column": None}],
        "limit": 12,
    }


def test_top_n_plan_keeps_grouping_and_numeric_aggregation() -> None:
    plan = plan_builder.build_plan(
        _schema(),
        operation="top_n",
        group_column="region",
        aggregation="sum",
        aggregation_column="amount",
        limit=5,
        filter_column="region",
        filter_operator="starts_with",
        filter_value="north",
    )

    assert plan["operation"] == "top_n"
    assert plan["group_by"] == ["region"]
    assert plan["aggregations"] == [{"function": "sum", "column": "amount"}]
    assert plan["limit"] == 5
    assert plan["filters"] == [
        {"column": "region", "operator": "starts_with", "value": "north"}
    ]


def test_null_filter_has_no_value() -> None:
    plan = plan_builder.build_plan(
        _schema(),
        operation="missing_values",
        filter_column="amount",
        filter_operator="is_null",
    )

    assert plan["filters"] == [{"column": "amount", "operator": "is_null"}]


def test_incompatible_column_is_rejected_before_a_request() -> None:
    with pytest.raises(plan_builder.PlanBuilderError, match="numeric"):
        plan_builder.build_plan(_schema(), operation="sum", column="region")


def test_incompatible_filter_operator_is_rejected() -> None:
    with pytest.raises(plan_builder.PlanBuilderError, match="not valid"):
        plan_builder.build_plan(
            _schema(),
            operation="count_rows",
            filter_column="region",
            filter_operator="gt",
            filter_value="north",
        )


def test_missing_column_choice_is_a_builder_error() -> None:
    with pytest.raises(plan_builder.PlanBuilderError, match="No column"):
        plan_builder.build_plan(_schema(), operation="sum", column=None)


def test_aggregation_columns_follow_schema_kinds() -> None:
    schema = _schema()
    assert plan_builder.columns_for_aggregation(schema, "sum") == ("amount",)
    assert plan_builder.columns_for_aggregation(schema, "min") == (
        "amount",
        "order_date",
    )
    assert plan_builder.date_columns(schema) == ("order_date",)
