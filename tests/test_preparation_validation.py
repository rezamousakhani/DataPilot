"""Dataset-aware preparation validation, including sequential schemas."""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.core.errors import InvalidPreparationPlanError
from datapilot.data.profiling import ColumnInfo, describe_columns
from datapilot.preparation.plan import PreparationPlan
from datapilot.preparation.validation import validate_plan


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.array(["north", "south", "north", "east"], dtype="string"),
            "amount": pd.array([10.5, 5.0, 10.5, 7.25], dtype="Float64"),
            "units": pd.array([1, 2, 1, 3], dtype="Int64"),
            "active": pd.array([True, False, True, True], dtype="boolean"),
            "signup": pd.to_datetime(
                ["2024-01-01", "2024-01-02", "2024-01-01", "2024-02-01"]
            ),
            "note": ["  hi  ", None, " x", "y "],
        }
    )


def _columns() -> tuple[ColumnInfo, ...]:
    return describe_columns(_frame())


def _plan(*operations: dict[str, object]) -> PreparationPlan:
    return PreparationPlan.model_validate({"operations": list(operations)})


def test_a_valid_plan_returns_the_final_schema() -> None:
    plan = _plan(
        {"kind": "rename_column", "column": "region", "new_name": "area"},
        {"kind": "drop_columns", "columns": ["note"]},
    )

    schema = validate_plan(plan, _columns())

    assert [column.name for column in schema] == [
        "area",
        "amount",
        "units",
        "active",
        "signup",
    ]
    assert schema[0].kind == "string"


def test_a_rename_is_visible_to_later_operations() -> None:
    accepted = _plan(
        {"kind": "rename_column", "column": "region", "new_name": "area"},
        {"kind": "filter_rows", "column": "area", "operator": "eq", "value": "north"},
    )
    validate_plan(accepted, _columns())

    rejected = _plan(
        {"kind": "rename_column", "column": "region", "new_name": "area"},
        {"kind": "filter_rows", "column": "region", "operator": "eq", "value": "north"},
    )
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(rejected, _columns())


def test_a_dropped_column_cannot_be_used_later() -> None:
    plan = _plan(
        {"kind": "drop_columns", "columns": ["note"]},
        {"kind": "trim_text", "columns": ["note"]},
    )

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, _columns())


@pytest.mark.parametrize(
    "operation",
    [
        {"kind": "drop_duplicates", "columns": ["missing"]},
        {"kind": "drop_missing", "how": "any", "columns": ["missing"]},
        {"kind": "fill_missing", "column": "missing", "value": 0},
        {"kind": "trim_text", "columns": ["missing"]},
        {"kind": "drop_columns", "columns": ["missing"]},
        {"kind": "rename_column", "column": "missing", "new_name": "x"},
        {"kind": "filter_rows", "column": "missing", "operator": "is_null"},
    ],
)
def test_unknown_columns_are_rejected(operation: dict[str, object]) -> None:
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(_plan(operation), _columns())


def test_renaming_onto_an_existing_column_is_rejected() -> None:
    plan = _plan(
        {"kind": "rename_column", "column": "region", "new_name": "amount"}
    )

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, _columns())


@pytest.mark.parametrize("column", ["amount", "units", "active", "signup"])
def test_trimming_a_non_text_column_is_rejected(column: str) -> None:
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(_plan({"kind": "trim_text", "columns": [column]}), _columns())


@pytest.mark.parametrize(
    ("column", "value"),
    [
        ("amount", "0"),
        ("amount", True),
        ("region", 1),
        ("region", True),
        ("units", 1.5),
        ("active", 1),
        ("active", "true"),
        ("signup", "2024-01-01"),
    ],
)
def test_an_incompatible_fill_value_is_rejected(column: str, value: object) -> None:
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(
            _plan({"kind": "fill_missing", "column": column, "value": value}),
            _columns(),
        )


def test_compatible_fill_values_are_accepted() -> None:
    plan = _plan(
        {"kind": "fill_missing", "column": "amount", "value": 0},
        {"kind": "fill_missing", "column": "units", "value": 0},
        {"kind": "fill_missing", "column": "region", "value": "unknown"},
        {"kind": "fill_missing", "column": "active", "value": False},
    )

    validate_plan(plan, _columns())


@pytest.mark.parametrize("column", ["region", "active"])
def test_ordering_a_non_numeric_column_is_rejected(column: str) -> None:
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(
            _plan(
                {
                    "kind": "filter_rows",
                    "column": column,
                    "operator": "gt",
                    "value": 1,
                }
            ),
            _columns(),
        )


@pytest.mark.parametrize(
    ("column", "operator", "value"),
    [
        ("amount", "eq", "10"),
        ("units", "eq", True),
        ("region", "eq", 1),
        ("active", "eq", "true"),
        ("amount", "in", [1, "2"]),
        ("region", "in", ["north", 2]),
    ],
)
def test_incompatible_filter_values_are_rejected(
    column: str, operator: str, value: object
) -> None:
    operation: dict[str, object] = {
        "kind": "filter_rows",
        "column": column,
        "operator": operator,
    }
    if operator in {"in", "not_in"}:
        operation["values"] = value
    else:
        operation["value"] = value

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(_plan(operation), _columns())


def test_datetime_comparisons_are_rejected_but_null_checks_are_allowed() -> None:
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(
            _plan(
                {
                    "kind": "filter_rows",
                    "column": "signup",
                    "operator": "eq",
                    "value": "2024-01-01",
                }
            ),
            _columns(),
        )

    validate_plan(
        _plan({"kind": "filter_rows", "column": "signup", "operator": "is_null"}),
        _columns(),
    )


def test_removing_every_column_is_rejected() -> None:
    every = [column.name for column in _columns()]

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(_plan({"kind": "drop_columns", "columns": every}), _columns())


def test_an_empty_schema_is_rejected() -> None:
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(_plan({"kind": "drop_duplicates"}), ())


def test_an_ambiguous_schema_is_rejected() -> None:
    columns = (
        ColumnInfo(name="a", kind="string", dtype="object"),
        ColumnInfo(name="a", kind="numeric", dtype="float64"),
    )

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(_plan({"kind": "drop_duplicates"}), columns)


def test_explicit_column_kinds_override_inference() -> None:
    """A future metadata manifest can declare kinds instead of inferring them.

    The declared kind must agree with the declared dtype: a column declared as
    text is stored as text, so trimming it stays a text operation.
    """

    plan = _plan({"kind": "trim_text", "columns": ["amount"]})
    declared = (ColumnInfo(name="amount", kind="string", dtype="string"),)

    assert validate_plan(plan, declared) == declared
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, _columns())


def test_a_declared_text_kind_with_a_non_text_dtype_is_rejected() -> None:
    """Kind and dtype must agree; otherwise trim would silently retype data."""

    plan = _plan({"kind": "trim_text", "columns": ["amount"]})
    declared = (ColumnInfo(name="amount", kind="string", dtype="Float64"),)

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, declared)


def test_trimming_a_categorical_column_is_rejected() -> None:
    """A categorical stores codes, so it is not a text column to trim."""

    plan = _plan({"kind": "trim_text", "columns": ["grade"]})
    declared = (ColumnInfo(name="grade", kind="string", dtype="category"),)

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, declared)


def test_filling_a_timedelta_column_is_rejected() -> None:
    """A duration column is not text, and a scalar fill would widen it."""

    frame = pd.DataFrame({"duration": pd.to_timedelta([1, 2, 3], unit="D")})
    plan = _plan(
        {"kind": "fill_missing", "column": "duration", "value": "1 day"},
    )

    # A text value satisfies the "string" kind, so only the dtype check rejects.
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, describe_columns(frame))


def test_filling_an_interval_column_is_rejected() -> None:
    """An interval column is not text, and a scalar fill would widen it."""

    frame = pd.DataFrame(
        {
            "band": pd.Series(
                pd.arrays.IntervalArray.from_tuples([(0.0, 1.0), (2.0, 3.0)])
            )
        }
    )
    plan = _plan({"kind": "fill_missing", "column": "band", "value": "x"})

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, describe_columns(frame))


def test_a_numeric_comparison_accepts_an_int_or_float_value() -> None:
    """The column kind is numeric, so int and float values are both meaningful."""

    plan = _plan(
        {"kind": "filter_rows", "column": "units", "operator": "gte", "value": 1.5},
        {"kind": "filter_rows", "column": "amount", "operator": "lt", "value": 10},
    )

    validate_plan(plan, _columns())


def test_filling_a_datetime_column_is_rejected() -> None:
    """A datetime fill would need a parsed value the plan cannot express."""

    plan = _plan(
        {"kind": "fill_missing", "column": "signup", "value": "2024-01-01"},
    )

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, _columns())


@pytest.mark.parametrize(
    "operation",
    [
        {"kind": "fill_missing", "column": "x", "value": 1},
        {"kind": "filter_rows", "column": "x", "operator": "eq", "value": 1},
    ],
)
def test_a_column_kind_that_cannot_be_compared_is_rejected(
    operation: dict[str, object],
) -> None:
    """An unrecognised kind must fail closed rather than guess a comparison."""

    plan = _plan(operation)

    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, (ColumnInfo(name="x", kind="mystery", dtype="object"),))


def test_dropping_columns_in_stages_cannot_reach_zero_columns() -> None:
    """The zero-column guard follows the simulated schema, not the first step."""

    plan = _plan(
        {"kind": "drop_columns", "columns": ["region", "amount", "units", "active"]},
        {"kind": "drop_columns", "columns": ["signup"]},
        {"kind": "drop_columns", "columns": ["note"]},
    )

    # Each step is legal on its own; together they would leave no columns.
    with pytest.raises(InvalidPreparationPlanError):
        validate_plan(plan, _columns())


def test_a_name_freed_by_an_earlier_drop_can_be_reused() -> None:
    """A collision is judged against the schema at that point in the sequence."""

    plan = _plan(
        {"kind": "drop_columns", "columns": ["note"]},
        {"kind": "rename_column", "column": "region", "new_name": "note"},
    )

    schema = validate_plan(plan, _columns())

    assert [column.name for column in schema] == [
        "note",
        "amount",
        "units",
        "active",
        "signup",
    ]
