"""Deterministic preparation execution and safety guarantees."""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.core.errors import InvalidPreparationPlanError
from datapilot.data.profiling import ColumnInfo
from datapilot.preparation.operations import execute_plan
from datapilot.preparation.plan import PreparationPlan


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.array(["north", "south", "north", "east"], dtype="string"),
            "amount": pd.array([10.5, 5.0, 10.5, 7.25], dtype="Float64"),
            "units": pd.array([1, 2, 1, 3], dtype="Int64"),
            "active": pd.array([True, False, True, True], dtype="boolean"),
            "note": ["  hi  ", None, " x", "y "],
        }
    )


def _plan(*operations: dict[str, object]) -> PreparationPlan:
    return PreparationPlan.model_validate({"operations": list(operations)})


def _numbers() -> pd.DataFrame:
    return pd.DataFrame({"n": pd.array([1, 2, None, 4], dtype="Int64")})


# ---------------------------------------------------------------------------
# Row operations
# ---------------------------------------------------------------------------


def test_drop_duplicates_keeps_the_first_occurrence() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "x", "y"]})

    result = execute_plan(frame, _plan({"kind": "drop_duplicates"}))

    assert result.frame.to_dict(orient="records") == [
        {"a": 1, "b": "x"},
        {"a": 2, "b": "y"},
    ]


def test_drop_duplicates_can_use_a_subset() -> None:
    frame = pd.DataFrame({"a": [1, 1, 2], "b": ["x", "y", "z"]})

    result = execute_plan(
        frame, _plan({"kind": "drop_duplicates", "columns": ["a"]})
    )

    assert result.frame["b"].tolist() == ["x", "z"]


def test_drop_missing_any_and_all() -> None:
    frame = pd.DataFrame({"a": [1, None, None], "b": ["x", "y", None]})

    any_rows = execute_plan(
        frame, _plan({"kind": "drop_missing", "how": "any"})
    )
    all_rows = execute_plan(
        frame, _plan({"kind": "drop_missing", "how": "all"})
    )

    assert len(any_rows.frame) == 1
    assert len(all_rows.frame) == 2


def test_drop_missing_respects_a_subset() -> None:
    frame = pd.DataFrame({"a": [1, None, 3], "b": [None, None, "z"]})

    result = execute_plan(
        frame,
        _plan({"kind": "drop_missing", "how": "any", "columns": ["b"]}),
    )

    assert result.frame["a"].tolist() == [3]


@pytest.mark.parametrize(
    ("operator", "expected"),
    [
        ("eq", [2]),
        ("ne", [1, None, 4]),
        ("gt", [4]),
        ("gte", [2, 4]),
        ("lt", [1]),
        ("lte", [1, 2]),
        ("is_null", [None]),
        ("not_null", [1, 2, 4]),
    ],
)
def test_scalar_filter_semantics(operator: str, expected: list[object]) -> None:
    operation: dict[str, object] = {
        "kind": "filter_rows",
        "column": "n",
        "operator": operator,
    }
    if operator not in {"is_null", "not_null"}:
        operation["value"] = 2

    result = execute_plan(_numbers(), _plan(operation))

    values = [None if pd.isna(value) else value for value in result.frame["n"]]
    assert values == expected


def test_list_filters_exclude_nulls() -> None:
    in_rows = execute_plan(
        _numbers(),
        _plan(
            {
                "kind": "filter_rows",
                "column": "n",
                "operator": "in",
                "values": [1, 4],
            }
        ),
    )
    not_in_rows = execute_plan(
        _numbers(),
        _plan(
            {
                "kind": "filter_rows",
                "column": "n",
                "operator": "not_in",
                "values": [1, 4],
            }
        ),
    )

    assert in_rows.frame["n"].tolist() == [1, 4]
    assert not_in_rows.frame["n"].tolist() == [2]


def test_a_filter_on_text_uses_exact_equality() -> None:
    result = execute_plan(
        _frame(),
        _plan(
            {
                "kind": "filter_rows",
                "column": "region",
                "operator": "eq",
                "value": "north",
            }
        ),
    )

    assert result.frame["region"].tolist() == ["north", "north"]


def test_boolean_filters_use_the_documented_null_semantics() -> None:
    """Booleans follow the same rule as every other kind, including nulls."""

    frame = pd.DataFrame({"flag": pd.array([True, False, None], dtype="boolean")})

    def kept(operation: dict[str, object]) -> list[object]:
        result = execute_plan(frame, _plan(operation))
        return [None if pd.isna(v) else v for v in result.frame["flag"]]

    assert kept(
        {"kind": "filter_rows", "column": "flag", "operator": "eq", "value": True}
    ) == [True]
    assert kept(
        {"kind": "filter_rows", "column": "flag", "operator": "in", "values": [False]}
    ) == [False]
    # ``ne`` matches nulls (IS DISTINCT FROM), so the missing value is kept.
    assert kept(
        {"kind": "filter_rows", "column": "flag", "operator": "ne", "value": True}
    ) == [False, None]
    assert kept(
        {"kind": "filter_rows", "column": "flag", "operator": "not_null"}
    ) == [True, False]


# ---------------------------------------------------------------------------
# Column operations
# ---------------------------------------------------------------------------


def test_fill_missing_preserves_nullable_dtypes() -> None:
    frame = _frame()

    result = execute_plan(
        frame,
        _plan(
            {"kind": "fill_missing", "column": "amount", "value": 0},
            {"kind": "fill_missing", "column": "units", "value": 0},
            {"kind": "fill_missing", "column": "region", "value": "unknown"},
            {"kind": "fill_missing", "column": "active", "value": False},
        ),
    )

    assert str(result.frame["amount"].dtype) == "Float64"
    assert str(result.frame["units"].dtype) == "Int64"
    assert str(result.frame["active"].dtype) == "boolean"
    assert result.frame["region"].tolist() == ["north", "south", "north", "east"]


def test_fill_missing_replaces_only_nulls() -> None:
    frame = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")})

    result = execute_plan(
        frame, _plan({"kind": "fill_missing", "column": "a", "value": 0})
    )

    assert result.frame["a"].tolist() == [1, 0, 3]


def test_trim_text_strips_and_keeps_nulls() -> None:
    frame = _frame()

    result = execute_plan(
        frame, _plan({"kind": "trim_text", "columns": ["note"]})
    )

    values = result.frame["note"].tolist()
    assert values[0] == "hi"
    assert values[1] is None or pd.isna(values[1])
    assert values[2] == "x"
    assert values[3] == "y"


def test_trim_text_passes_non_text_values_through() -> None:
    frame = pd.DataFrame({"mixed": pd.Series(["  a  ", None, 7], dtype=object)})

    result = execute_plan(
        frame, _plan({"kind": "trim_text", "columns": ["mixed"]})
    )

    assert result.frame["mixed"].tolist() == ["a", None, 7]


def test_trim_text_keeps_the_column_dtype() -> None:
    frame = _frame()
    before = frame["note"].dtype

    result = execute_plan(
        frame, _plan({"kind": "trim_text", "columns": ["note"]})
    )

    assert result.frame["note"].dtype == before


def test_drop_columns_removes_only_the_named_columns() -> None:
    result = execute_plan(
        _frame(), _plan({"kind": "drop_columns", "columns": ["note", "active"]})
    )

    assert list(result.frame.columns) == ["region", "amount", "units"]


def test_rename_column_keeps_position_and_values() -> None:
    result = execute_plan(
        _frame(),
        _plan({"kind": "rename_column", "column": "region", "new_name": "area"}),
    )

    assert list(result.frame.columns) == [
        "area",
        "amount",
        "units",
        "active",
        "note",
    ]
    assert result.frame["area"].tolist() == ["north", "south", "north", "east"]


# ---------------------------------------------------------------------------
# Sequencing and metadata
# ---------------------------------------------------------------------------


def test_operations_run_in_order_against_the_evolving_schema() -> None:
    plan = _plan(
        {"kind": "trim_text", "columns": ["note"]},
        {"kind": "rename_column", "column": "note", "new_name": "comment"},
        {"kind": "filter_rows", "column": "comment", "operator": "not_null"},
        {"kind": "drop_columns", "columns": ["comment", "active"]},
    )

    result = execute_plan(_frame(), plan)

    assert list(result.frame.columns) == ["region", "amount", "units"]
    assert len(result.frame) == 3
    assert [effect.kind for effect in result.effects] == [
        "trim_text",
        "rename_column",
        "filter_rows",
        "drop_columns",
    ]


def test_effects_report_counts_and_column_names_only() -> None:
    plan = _plan(
        {"kind": "filter_rows", "column": "region", "operator": "eq", "value": "north"},
        {"kind": "drop_columns", "columns": ["note"]},
    )

    result = execute_plan(_frame(), plan)

    assert result.rows_before == 4
    assert result.rows_after == 2
    assert result.columns_before == ("region", "amount", "units", "active", "note")
    assert result.columns_after == ("region", "amount", "units", "active")
    assert result.effects[0].rows_removed == 2
    assert result.effects[1].columns_removed == ("note",)
    # No cell value leaks into execution metadata.
    assert "north" not in repr(result.effects)


def test_index_labels_are_preserved_and_no_index_column_is_added() -> None:
    plan = _plan(
        {"kind": "filter_rows", "column": "units", "operator": "gt", "value": 1}
    )

    result = execute_plan(_frame(), plan)

    assert list(result.frame.index) == [1, 3]
    assert "index" not in result.frame.columns


# ---------------------------------------------------------------------------
# Safety
# ---------------------------------------------------------------------------


def test_the_source_frame_is_never_modified() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    plan = _plan(
        {"kind": "trim_text", "columns": ["note"]},
        {"kind": "fill_missing", "column": "amount", "value": 0},
        {"kind": "drop_columns", "columns": ["units"]},
        {"kind": "filter_rows", "column": "active", "operator": "eq", "value": True},
    )

    result = execute_plan(frame, plan)

    pd.testing.assert_frame_equal(frame, original)
    assert result.frame is not frame


def test_an_empty_result_is_rejected_and_the_source_is_untouched() -> None:
    frame = _frame()
    original = frame.copy(deep=True)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(
            frame,
            _plan(
                {
                    "kind": "filter_rows",
                    "column": "region",
                    "operator": "eq",
                    "value": "nowhere",
                }
            ),
        )

    pd.testing.assert_frame_equal(frame, original)


def test_dropping_every_column_is_rejected() -> None:
    every = list(_frame().columns)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(_frame(), _plan({"kind": "drop_columns", "columns": every}))


def test_an_invalid_plan_is_rejected_before_any_transformation() -> None:
    frame = _frame()
    original = frame.copy(deep=True)
    plan = _plan(
        {"kind": "trim_text", "columns": ["note"]},
        {"kind": "filter_rows", "column": "missing", "operator": "is_null"},
    )

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(frame, plan)

    pd.testing.assert_frame_equal(frame, original)


def test_untouched_columns_keep_their_dtypes() -> None:
    frame = _frame()

    result = execute_plan(
        frame, _plan({"kind": "drop_duplicates", "columns": ["region"]})
    )

    for column in ["region", "amount", "units", "active"]:
        assert result.frame[column].dtype == frame[column].dtype


# ---------------------------------------------------------------------------
# Categorical columns: a code store, not a text column
# ---------------------------------------------------------------------------


def _categorical() -> pd.DataFrame:
    return pd.DataFrame({"grade": pd.Categorical(["a", "b", None, "a"])})


def test_filling_a_categorical_column_with_an_existing_category_is_supported() -> None:
    frame = _categorical()

    result = execute_plan(
        frame, _plan({"kind": "fill_missing", "column": "grade", "value": "a"})
    )

    assert result.frame["grade"].tolist() == ["a", "b", "a", "a"]
    # Filling with a known category must not silently widen the dtype.
    assert isinstance(result.frame["grade"].dtype, pd.CategoricalDtype)


def test_filling_a_categorical_column_with_a_new_category_is_a_domain_error() -> None:
    """An unknown category must never surface as a raw Pandas exception."""

    frame = _categorical()
    original = frame.copy(deep=True)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(
            frame, _plan({"kind": "fill_missing", "column": "grade", "value": "zzz"})
        )

    pd.testing.assert_frame_equal(frame, original)


def test_a_pandas_fill_failure_is_translated_to_a_domain_error(monkeypatch) -> None:
    """Any residual Pandas error is translated; no library exception escapes."""

    frame = pd.DataFrame({"a": pd.array([1, None, 3], dtype="Int64")})

    def _boom(*_args, **_kwargs):
        raise ValueError("pandas refused the fill")

    monkeypatch.setattr(pd.Series, "fillna", _boom)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(frame, _plan({"kind": "fill_missing", "column": "a", "value": 0}))


def test_trimming_a_categorical_column_is_rejected() -> None:
    """Trim refuses a code store rather than silently retyping it."""

    frame = _categorical()
    original = frame.copy(deep=True)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(frame, _plan({"kind": "trim_text", "columns": ["grade"]}))

    pd.testing.assert_frame_equal(frame, original)


# ---------------------------------------------------------------------------
# Duration and interval columns: never widened by a scalar fill
# ---------------------------------------------------------------------------


def _timedelta_frame() -> pd.DataFrame:
    return pd.DataFrame({"duration": pd.to_timedelta([1, 2, 3], unit="D")})


def _interval_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "band": pd.Series(
                pd.arrays.IntervalArray.from_tuples([(0.0, 1.0), (2.0, 3.0)])
            )
        }
    )


def test_filling_a_timedelta_column_is_rejected_and_keeps_the_frame() -> None:
    frame = _timedelta_frame()
    original = frame.copy(deep=True)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(
            frame, _plan({"kind": "fill_missing", "column": "duration", "value": "1 day"})
        )

    pd.testing.assert_frame_equal(frame, original)
    assert frame["duration"].dtype == original["duration"].dtype


def test_filling_an_interval_column_is_rejected_and_keeps_the_frame() -> None:
    frame = _interval_frame()
    original = frame.copy(deep=True)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(
            frame, _plan({"kind": "fill_missing", "column": "band", "value": "x"})
        )

    pd.testing.assert_frame_equal(frame, original)
    assert frame["band"].dtype == original["band"].dtype


def test_a_supplied_schema_cannot_bypass_the_duration_guard() -> None:
    """Validation may be overridden; execution still refuses to widen the type."""

    frame = _timedelta_frame()
    declared = (ColumnInfo(name="duration", kind="string", dtype="string"),)

    with pytest.raises(InvalidPreparationPlanError):
        execute_plan(
            frame,
            _plan({"kind": "fill_missing", "column": "duration", "value": "1 day"}),
            columns=declared,
        )

    assert frame["duration"].dtype == "timedelta64[us]"
