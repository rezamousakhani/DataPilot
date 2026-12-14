"""Plan construction and Apply-attempt bookkeeping.

The contract test imports the backend schema directly: the frontend may not
import it at runtime, so this is the one place that proves the two vocabularies
still agree.
"""

from __future__ import annotations

from typing import get_args

import pytest

from datapilot.preparation import plan as backend_plan
from frontend import prepare

BACKEND_OPERATION_CLASSES = (
    backend_plan.DropDuplicatesOperation,
    backend_plan.DropMissingOperation,
    backend_plan.FillMissingOperation,
    backend_plan.TrimTextOperation,
    backend_plan.DropColumnsOperation,
    backend_plan.RenameColumnOperation,
    backend_plan.FilterRowsOperation,
)


def _backend_operation_kinds() -> set[str]:
    kinds: set[str] = set()
    for model in BACKEND_OPERATION_CLASSES:
        annotation = model.model_fields["kind"].annotation
        kinds.update(get_args(annotation))
    return kinds


# ---------------------------------------------------------------------------
# Contract consistency with the backend schema
# ---------------------------------------------------------------------------


def test_operation_kinds_match_the_backend_schema() -> None:
    assert set(prepare.OPERATION_KINDS) == _backend_operation_kinds()


def test_filter_operators_match_the_backend_schema() -> None:
    assert set(prepare.FILTER_OPERATORS) == set(
        get_args(backend_plan.FilterOperator)
    )


def test_operator_groups_match_the_backend_schema() -> None:
    assert prepare.NULL_OPERATORS == backend_plan._NULL_OPERATORS
    assert prepare.LIST_OPERATORS == backend_plan._LIST_OPERATORS


@pytest.mark.parametrize(
    ("frontend_value", "backend_value"),
    [
        (prepare.PLAN_VERSION, backend_plan.PLAN_VERSION),
        (prepare.MAX_OPERATIONS, backend_plan.MAX_OPERATIONS),
        (
            prepare.MAX_COLUMNS_PER_OPERATION,
            backend_plan.MAX_COLUMNS_PER_OPERATION,
        ),
        (prepare.MAX_FILTER_VALUES, backend_plan.MAX_FILTER_VALUES),
        (prepare.MAX_TEXT_VALUE_CHARS, backend_plan.MAX_TEXT_VALUE_CHARS),
    ],
)
def test_limits_match_the_backend_schema(
    frontend_value: int, backend_value: int
) -> None:
    assert frontend_value == backend_value


# ---------------------------------------------------------------------------
# Payloads
# ---------------------------------------------------------------------------


def _operation(kind: str, **fields: object) -> dict[str, object]:
    return prepare.build_operation(kind, **fields)


def test_drop_duplicates_payload_covers_all_and_some_columns() -> None:
    assert _operation("drop_duplicates") == {
        "kind": "drop_duplicates",
        "columns": None,
    }
    assert _operation("drop_duplicates", columns=["region"]) == {
        "kind": "drop_duplicates",
        "columns": ["region"],
    }


def test_drop_missing_payload_carries_the_rule() -> None:
    assert _operation("drop_missing", how="all", columns=None) == {
        "kind": "drop_missing",
        "how": "all",
        "columns": None,
    }


def test_fill_missing_payload_keeps_the_value_type() -> None:
    assert _operation("fill_missing", column="score", value=0) == {
        "kind": "fill_missing",
        "column": "score",
        "value": 0,
    }
    assert _operation("fill_missing", column="note", value="")["value"] == ""
    assert _operation("fill_missing", column="active", value=False)["value"] is False


def test_trim_and_drop_columns_payloads() -> None:
    assert _operation("trim_text", columns=["note", "region"]) == {
        "kind": "trim_text",
        "columns": ["note", "region"],
    }
    assert _operation("drop_columns", columns=["note"]) == {
        "kind": "drop_columns",
        "columns": ["note"],
    }


def test_rename_column_payload() -> None:
    assert _operation("rename_column", column="score", new_name="points") == {
        "kind": "rename_column",
        "column": "score",
        "new_name": "points",
    }


@pytest.mark.parametrize(
    ("operator", "fields", "expected"),
    [
        ("gt", {"value": 10}, {"value": 10}),
        ("is_null", {}, {}),
        ("not_null", {}, {}),
        ("in", {"values": [1, 2]}, {"values": [1, 2]}),
        ("not_in", {"values": ["a"]}, {"values": ["a"]}),
    ],
)
def test_filter_payload_matches_the_operator_shape(
    operator: str, fields: dict[str, object], expected: dict[str, object]
) -> None:
    payload = _operation("filter_rows", column="score", operator=operator, **fields)

    assert payload["kind"] == "filter_rows"
    assert payload["operator"] == operator
    assert payload["column"] == "score"
    for key in ("value", "values"):
        assert payload.get(key) == expected.get(key)
        assert (key in payload) is (key in expected)


@pytest.mark.parametrize(
    "operation",
    [
        _operation("drop_duplicates", columns=["a", "b"]),
        _operation("drop_missing", how="any", columns=["a"]),
        _operation("fill_missing", column="a", value=1.5),
        _operation("fill_missing", column="a", value="text"),
        _operation("trim_text", columns=["a"]),
        _operation("drop_columns", columns=["a", "b"]),
        _operation("rename_column", column="a", new_name="b"),
        _operation("filter_rows", column="a", operator="eq", value=True),
        _operation("filter_rows", column="a", operator="in", values=[1, 2, 3]),
        _operation("filter_rows", column="a", operator="is_null"),
    ],
    ids=lambda operation: f"{operation['kind']}-{operation.get('operator', '')}",
)
def test_every_built_operation_is_accepted_by_the_backend(
    operation: dict[str, object],
) -> None:
    """The payload must satisfy the real discriminated union, not just ours."""

    plan = prepare.build_plan([operation])

    parsed = backend_plan.PreparationPlan.model_validate(plan)
    assert len(parsed.operations) == 1


def test_build_plan_wraps_the_operations_with_a_version() -> None:
    plan = prepare.build_plan([_operation("drop_duplicates")])

    assert plan == {
        "version": prepare.PLAN_VERSION,
        "operations": [{"kind": "drop_duplicates", "columns": None}],
    }


# ---------------------------------------------------------------------------
# Local validation
# ---------------------------------------------------------------------------


def test_build_plan_requires_at_least_one_operation() -> None:
    with pytest.raises(prepare.PlanError):
        prepare.build_plan([])


def test_build_plan_enforces_the_operation_limit() -> None:
    operations = [_operation("drop_duplicates")] * prepare.MAX_OPERATIONS
    assert len(prepare.build_plan(operations)["operations"]) == prepare.MAX_OPERATIONS

    with pytest.raises(prepare.PlanError):
        prepare.build_plan([*operations, _operation("drop_duplicates")])


@pytest.mark.parametrize(
    ("kind", "fields"),
    [
        ("drop_columns", {"columns": []}),
        ("trim_text", {"columns": []}),
        ("drop_columns", {"columns": ["a", "a"]}),
        ("rename_column", {"column": "a", "new_name": "a"}),
        ("rename_column", {"column": "a", "new_name": ""}),
        ("fill_missing", {"column": "a", "value": None}),
        ("fill_missing", {"column": "a", "value": float("nan")}),
        ("fill_missing", {"column": "a", "value": "x" * 1_001}),
        ("drop_missing", {"how": "some", "columns": None}),
        ("filter_rows", {"column": "a", "operator": "gt"}),
        ("filter_rows", {"column": "a", "operator": "gt", "values": [1]}),
        ("filter_rows", {"column": "a", "operator": "in"}),
        ("filter_rows", {"column": "a", "operator": "in", "values": []}),
        ("filter_rows", {"column": "a", "operator": "in", "value": 1}),
        ("filter_rows", {"column": "a", "operator": "is_null", "value": 1}),
        ("filter_rows", {"column": "a", "operator": "contains", "value": 1}),
        ("drop_columns", {"columns": ["a" * 129]}),
        ("drop_columns", {"columns": ["bad\x00name"]}),
        ("unknown_kind", {}),
    ],
)
def test_invalid_selections_are_refused(kind: str, fields: dict[str, object]) -> None:
    with pytest.raises(prepare.PlanError):
        prepare.build_operation(kind, **fields)


def test_column_selection_limit_is_enforced() -> None:
    too_many = [f"c{index}" for index in range(prepare.MAX_COLUMNS_PER_OPERATION + 1)]

    with pytest.raises(prepare.PlanError):
        prepare.build_operation("drop_columns", columns=too_many)


def test_value_count_limit_is_enforced() -> None:
    too_many = list(range(prepare.MAX_FILTER_VALUES + 1))

    with pytest.raises(prepare.PlanError):
        prepare.build_operation(
            "filter_rows", column="a", operator="in", values=too_many
        )


# ---------------------------------------------------------------------------
# Kind-aware operator and column helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kind", "expected"),
    [
        ("numeric", set(prepare.FILTER_OPERATORS)),
        ("string", {"eq", "ne", "in", "not_in", "is_null", "not_null"}),
        ("boolean", {"eq", "ne", "in", "not_in", "is_null", "not_null"}),
        ("datetime", {"is_null", "not_null"}),
    ],
)
def test_operators_follow_the_backend_kind_rules(kind: str, expected: set[str]) -> None:
    assert set(prepare.operators_for_kind(kind)) == expected


def test_fill_and_trim_support_follow_the_backend_rules() -> None:
    assert prepare.supports_fill("numeric") is True
    assert prepare.supports_fill("string") is True
    assert prepare.supports_fill("datetime") is False
    assert prepare.supports_trim("string") is True
    assert prepare.supports_trim("numeric") is False


def test_operation_summaries_describe_each_kind() -> None:
    for kind in prepare.OPERATION_KINDS:
        fields: dict[str, object] = {}
        if kind == "drop_missing":
            fields["how"] = "any"
        elif kind == "fill_missing":
            fields.update({"column": "a", "value": 1})
        elif kind == "rename_column":
            fields.update({"column": "a", "new_name": "b"})
        elif kind == "filter_rows":
            fields.update({"column": "a", "operator": "eq", "value": 1})
        elif kind in ("trim_text", "drop_columns"):
            fields["columns"] = ["a"]

        summary = prepare.operation_summary(prepare.build_operation(kind, **fields))

        assert summary
        assert summary != "Unsupported operation"


# ---------------------------------------------------------------------------
# Apply attempts
# ---------------------------------------------------------------------------


PLAN = {"version": 1, "operations": [{"kind": "drop_duplicates", "columns": None}]}


def test_operation_ids_are_32_hex_characters() -> None:
    identifier = prepare.new_operation_id()

    assert len(identifier) == 32
    assert all(character in "0123456789abcdef" for character in identifier)
    assert identifier != prepare.new_operation_id()


def test_ensure_attempt_reuses_the_identifier_for_the_same_request() -> None:
    attempt = prepare.new_attempt("a" * 32, PLAN)

    reused, created = prepare.ensure_attempt(attempt, "a" * 32, dict(PLAN))

    assert created is False
    assert reused is attempt


def test_ensure_attempt_rotates_when_the_plan_changes() -> None:
    attempt = prepare.new_attempt("a" * 32, PLAN)
    changed = {"version": 1, "operations": [{"kind": "drop_duplicates", "columns": ["x"]}]}

    replacement, created = prepare.ensure_attempt(attempt, "a" * 32, changed)

    assert created is True
    assert replacement.operation_id != attempt.operation_id
    assert replacement.plan == changed


def test_ensure_attempt_rotates_when_the_dataset_changes() -> None:
    attempt = prepare.new_attempt("a" * 32, PLAN)

    replacement, created = prepare.ensure_attempt(attempt, "b" * 32, PLAN)

    assert created is True
    assert replacement.operation_id != attempt.operation_id
    assert replacement.dataset_id == "b" * 32


def test_ensure_attempt_starts_one_when_none_exists() -> None:
    attempt, created = prepare.ensure_attempt(None, "a" * 32, PLAN)

    assert created is True
    assert attempt.dataset_id == "a" * 32
    assert attempt.operation_id


def test_attempt_keeps_its_identifier_across_repeated_checks() -> None:
    """A retry loop must not rotate the identifier on its own."""

    attempt = prepare.new_attempt("a" * 32, PLAN)
    identifier = attempt.operation_id

    for _ in range(5):
        attempt, created = prepare.ensure_attempt(attempt, "a" * 32, PLAN)
        assert created is False

    assert attempt.operation_id == identifier


# ---------------------------------------------------------------------------
# List-value parsing
# ---------------------------------------------------------------------------


def test_text_values_keep_leading_and_trailing_whitespace() -> None:
    raw = " north\nnorth \nnorth\n   "

    assert prepare.parse_list_values("string", raw) == [
        " north",
        "north ",
        "north",
        "   ",
    ]


def test_blank_lines_are_separators_not_values() -> None:
    assert prepare.parse_list_values("string", "a\n\n b \n") == ["a", " b "]


def test_the_empty_literal_is_an_intentional_empty_string() -> None:
    assert prepare.parse_list_values("string", '""\nnorth') == ["", "north"]


def test_an_empty_text_list_is_rejected() -> None:
    with pytest.raises(prepare.PlanError):
        prepare.parse_list_values("string", "\n\n")


def test_numeric_values_are_trimmed_and_typed() -> None:
    assert prepare.parse_list_values("numeric", " 1 \n2.5\n3.0 ") == [1, 2.5, 3]


def test_boolean_values_are_normalised() -> None:
    assert prepare.parse_list_values("boolean", " true \nno\n1\n0 ") == [
        True,
        False,
        True,
        False,
    ]


def test_an_invalid_numeric_value_is_rejected() -> None:
    with pytest.raises(prepare.PlanError):
        prepare.parse_list_values("numeric", "1\nnorth")


def test_an_invalid_boolean_value_is_rejected() -> None:
    with pytest.raises(prepare.PlanError):
        prepare.parse_list_values("boolean", "maybe")


def test_parsed_text_values_reach_the_plan_exactly() -> None:
    values = prepare.parse_list_values("string", ' north\nnorth \nnorth\n""')

    operation = prepare.build_operation(
        "filter_rows", column="region", operator="in", values=values
    )

    assert operation == {
        "kind": "filter_rows",
        "column": "region",
        "operator": "in",
        "values": [" north", "north ", "north", ""],
    }
