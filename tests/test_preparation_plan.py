"""Preparation plan schema and canonical hashing."""

from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from datapilot.preparation.plan import (
    MAX_COLUMNS_PER_OPERATION,
    MAX_FILTER_VALUES,
    MAX_OPERATIONS,
    MAX_TEXT_VALUE_CHARS,
    PreparationPlan,
    canonical_digest,
    canonical_json,
    canonical_payload,
    plan_hash,
)


def _plan(*operations: dict[str, object]) -> PreparationPlan:
    return PreparationPlan.model_validate({"operations": list(operations)})


def _valid_operations() -> list[dict[str, object]]:
    return [
        {"kind": "drop_duplicates", "columns": ["region"]},
        {"kind": "drop_missing", "how": "any", "columns": ["region", "amount"]},
        {"kind": "fill_missing", "column": "amount", "value": 0},
        {"kind": "trim_text", "columns": ["region"]},
        {"kind": "drop_columns", "columns": ["note"]},
        {"kind": "rename_column", "column": "region", "new_name": "area"},
        {
            "kind": "filter_rows",
            "column": "amount",
            "operator": "gte",
            "value": 1,
        },
    ]


# ---------------------------------------------------------------------------
# Shape
# ---------------------------------------------------------------------------


def test_a_plan_accepts_every_operation() -> None:
    plan = PreparationPlan.model_validate({"operations": _valid_operations()})

    assert plan.version == 1
    assert [operation.kind for operation in plan.operations] == [
        "drop_duplicates",
        "drop_missing",
        "fill_missing",
        "trim_text",
        "drop_columns",
        "rename_column",
        "filter_rows",
    ]


def test_a_plan_requires_at_least_one_operation() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate({"operations": []})


def test_too_many_operations_are_rejected() -> None:
    operations = [{"kind": "drop_duplicates"} for _ in range(MAX_OPERATIONS + 1)]

    with pytest.raises(ValidationError):
        PreparationPlan.model_validate({"operations": operations})


def test_an_unknown_operation_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate({"operations": [{"kind": "run_python"}]})


def test_extra_fields_are_rejected_at_every_level() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "drop_duplicates"}], "script": "print(1)"}
        )
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "drop_duplicates", "sql": "DROP TABLE x"}]}
        )


def test_an_unsupported_plan_version_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"version": 2, "operations": [{"kind": "drop_duplicates"}]}
        )


@pytest.mark.parametrize(
    "operation",
    [
        {"kind": "drop_missing"},
        {"kind": "drop_missing", "how": "some"},
        {"kind": "fill_missing", "column": "amount"},
        {"kind": "fill_missing", "column": "amount", "value": None},
        {"kind": "trim_text"},
        {"kind": "trim_text", "columns": "region"},
        {"kind": "drop_columns"},
        {"kind": "rename_column", "column": "region"},
        {"kind": "filter_rows", "column": "amount"},
        {"kind": "filter_rows", "column": "amount", "operator": "between"},
    ],
)
def test_malformed_operations_are_rejected(operation: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate({"operations": [operation]})


@pytest.mark.parametrize("kind", ["drop_duplicates", "drop_missing", "trim_text"])
def test_duplicate_column_references_are_rejected(kind: str) -> None:
    operation: dict[str, object] = {"kind": kind, "columns": ["a", "a"]}
    if kind == "drop_missing":
        operation["how"] = "any"

    with pytest.raises(ValidationError):
        PreparationPlan.model_validate({"operations": [operation]})


def test_an_empty_column_list_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "drop_columns", "columns": []}]}
        )


def test_too_many_columns_are_rejected() -> None:
    columns = [f"c{index}" for index in range(MAX_COLUMNS_PER_OPERATION + 1)]

    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "drop_columns", "columns": columns}]}
        )


def test_renaming_a_column_to_itself_is_rejected() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {"kind": "rename_column", "column": "region", "new_name": "region"}
                ]
            }
        )


# ---------------------------------------------------------------------------
# Filter shape
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("operator", ["is_null", "not_null"])
def test_null_operators_take_no_value(operator: str) -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {"kind": "filter_rows", "column": "a", "operator": operator, "value": 1}
                ]
            }
        )


@pytest.mark.parametrize("operator", ["eq", "ne", "gt", "gte", "lt", "lte"])
def test_scalar_operators_require_exactly_one_value(operator: str) -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "filter_rows", "column": "a", "operator": operator}]}
        )
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {
                        "kind": "filter_rows",
                        "column": "a",
                        "operator": operator,
                        "value": 1,
                        "values": [1],
                    }
                ]
            }
        )


@pytest.mark.parametrize("operator", ["in", "not_in"])
def test_list_operators_require_a_bounded_list(operator: str) -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "filter_rows", "column": "a", "operator": operator}]}
        )
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {"kind": "filter_rows", "column": "a", "operator": operator, "values": []}
                ]
            }
        )
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {
                        "kind": "filter_rows",
                        "column": "a",
                        "operator": operator,
                        "values": list(range(MAX_FILTER_VALUES + 1)),
                    }
                ]
            }
        )


def test_a_list_operator_rejects_a_scalar_value() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {
                        "kind": "filter_rows",
                        "column": "a",
                        "operator": "in",
                        "value": 1,
                        "values": [1],
                    }
                ]
            }
        )


def test_a_filter_value_must_be_a_scalar() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {
                        "kind": "filter_rows",
                        "column": "a",
                        "operator": "eq",
                        "value": {"nested": 1},
                    }
                ]
            }
        )


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_values_are_rejected(value: float) -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {"operations": [{"kind": "fill_missing", "column": "a", "value": value}]}
        )
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {"kind": "filter_rows", "column": "a", "operator": "eq", "value": value}
                ]
            }
        )


def test_text_values_are_bounded() -> None:
    with pytest.raises(ValidationError):
        PreparationPlan.model_validate(
            {
                "operations": [
                    {
                        "kind": "fill_missing",
                        "column": "a",
                        "value": "x" * (MAX_TEXT_VALUE_CHARS + 1),
                    }
                ]
            }
        )


# ---------------------------------------------------------------------------
# Canonical form and hashing
# ---------------------------------------------------------------------------


def test_identical_plans_hash_identically() -> None:
    first = _plan({"kind": "fill_missing", "column": "a", "value": 0})
    second = _plan({"kind": "fill_missing", "column": "a", "value": 0})

    assert plan_hash(first) == plan_hash(second)
    assert len(plan_hash(first)) == 64


def test_different_plans_hash_differently() -> None:
    zero = _plan({"kind": "fill_missing", "column": "a", "value": 0})
    one = _plan({"kind": "fill_missing", "column": "a", "value": 1})
    dropped = _plan({"kind": "drop_duplicates"})

    assert len({plan_hash(zero), plan_hash(one), plan_hash(dropped)}) == 3


def test_key_order_does_not_affect_the_hash() -> None:
    first = PreparationPlan.model_validate(
        {
            "operations": [
                {"kind": "filter_rows", "column": "a", "operator": "gte", "value": 1}
            ]
        }
    )
    second = PreparationPlan.model_validate(
        {
            "operations": [
                {"value": 1, "operator": "gte", "column": "a", "kind": "filter_rows"}
            ]
        }
    )

    assert plan_hash(first) == plan_hash(second)


def test_the_version_is_part_of_the_canonical_payload_and_hash() -> None:
    plan = _plan({"kind": "drop_duplicates"})
    payload = canonical_payload(plan)

    assert payload["version"] == 1
    # The digest covers the whole payload, so a different schema version can
    # never collide with the current one.
    assert canonical_digest(payload) == plan_hash(plan)
    assert canonical_digest({**payload, "version": 2}) != plan_hash(plan)


def test_the_canonical_json_is_sorted_and_compact() -> None:
    plan = _plan({"kind": "drop_duplicates", "columns": ["b", "a"]})
    text = canonical_json(plan)

    assert " " not in text
    assert text.startswith('{"operations":')
    assert json.loads(text) == canonical_payload(plan)


def test_optional_fields_are_materialised_consistently() -> None:
    explicit = PreparationPlan.model_validate(
        {"operations": [{"kind": "drop_duplicates", "columns": None}]}
    )
    omitted = PreparationPlan.model_validate(
        {"operations": [{"kind": "drop_duplicates"}]}
    )

    assert plan_hash(explicit) == plan_hash(omitted)


def test_a_non_plan_cannot_be_hashed() -> None:
    with pytest.raises(TypeError):
        plan_hash({"operations": []})  # type: ignore[arg-type]
