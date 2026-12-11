"""Claim validation against the real result contract.

Most tests build an ``AnalysisResult`` directly so the assertion is about the
validation rule, not about the engine. The tests that need the engine to
establish a fact (effective ordering, truncation reachability) say so.
"""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.ai import formatting
from datapilot.ai.explanation import (
    ClaimValidation,
    RejectionReason,
    validate_claims,
)
from datapilot.analysis.compiler import (
    OrderTerm,
    compile_plan,
    effective_ordering,
)
from datapilot.analysis.plan import AnalysisPlan, DateGrouping
from datapilot.analysis.results import (
    AnalysisResult,
    AppliedFilter,
    ExecutionMetadata,
)
from datapilot.analysis.validation import describe_columns
from datapilot.schemas.explanation import (
    CellClaim,
    CountClaim,
    ExplanationDraft,
    ExtremeClaim,
    FilterClaim,
)


def make_result(
    *,
    operation: str = "group_by",
    rows: list[dict[str, object]] | None = None,
    source: int | None = None,
    matched: int | None = None,
    truncated: bool = False,
    row_limit: int | None = None,
    group_by: tuple[str, ...] = (),
    date_grouping: DateGrouping | None = None,
    filters: tuple[tuple[str, str], ...] = (),
) -> AnalysisResult:
    """Build a contract-valid result without executing a query."""

    body = [] if rows is None else rows
    matched_rows = len(body) if matched is None else matched
    if source is None:
        source = max(matched_rows, len(body))
    if row_limit is None:
        row_limit = max(len(body), 1) if truncated else 100
    return AnalysisResult(
        dataset_id="ds",
        operation=operation,
        columns_used=[],
        group_by=list(group_by),
        date_grouping=date_grouping,
        filters_applied=[
            AppliedFilter(column=column, operator=operator)
            for column, operator in filters
        ],
        source_row_count=source,
        matched_row_count=matched_rows,
        result_row_count=len(body),
        rows=body,
        execution=ExecutionMetadata(
            duration_ms=1.0,
            sql="SELECT 1",
            parameter_count=0,
            row_limit=row_limit,
            truncated=truncated,
        ),
        evidence=[],
        limitations=[],
    )


def validate(claims, result, ordering=(), *, payload=None):
    return validate_claims(
        ExplanationDraft(claims=claims), result, ordering, payload=payload
    )


def payload_of(*rows: tuple[int, dict[str, object]]) -> dict[str, object]:
    """Build a minimal payload that exposes exactly these rows and columns."""

    return {
        "rows": [
            {"row": index, "values": values} for index, values in rows
        ]
    }


# ---------------------------------------------------------------------------
# cell
# ---------------------------------------------------------------------------


def test_cell_claim_on_a_returned_row_is_accepted() -> None:
    result = make_result(operation="count_rows", rows=[{"row_count": 3}], matched=3)
    claim = CellClaim(kind="cell", row=0, column="row_count")

    outcome = validate([claim], result)

    assert isinstance(outcome, ClaimValidation)
    assert outcome.accepted == (claim,)
    assert outcome.rejections == ()
    assert outcome.has_accepted is True
    assert outcome.all_rejected is False


def test_cell_claim_past_the_returned_rows_is_rejected() -> None:
    result = make_result(rows=[{"v": 1.0}])
    outcome = validate([CellClaim(kind="cell", row=1, column="v")], result)

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.ROW_OUT_OF_BOUNDS
    ]
    assert outcome.rejections[0].position == 0
    assert outcome.accepted == ()


def test_cell_claim_on_a_missing_column_is_rejected() -> None:
    result = make_result(rows=[{"v": 1.0}])
    outcome = validate([CellClaim(kind="cell", row=0, column="nope")], result)

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.COLUMN_NOT_FOUND
    ]


def test_cell_claim_may_reference_a_null_value() -> None:
    result = make_result(rows=[{"v": None}])
    outcome = validate([CellClaim(kind="cell", row=0, column="v")], result)

    assert outcome.accepted != ()


@pytest.mark.parametrize("value", [True, False, 7, -7, 1.5, "text", ""])
def test_cell_claim_accepts_every_renderable_scalar(value: object) -> None:
    result = make_result(rows=[{"v": value}])
    outcome = validate([CellClaim(kind="cell", row=0, column="v")], result)

    assert outcome.accepted != ()


def test_cell_claim_rejects_a_container_value() -> None:
    result = make_result(rows=[{"v": [1, 2]}])
    outcome = validate([CellClaim(kind="cell", row=0, column="v")], result)

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.UNSUPPORTED_VALUE_TYPE
    ]


# ---------------------------------------------------------------------------
# displayed extremes
# ---------------------------------------------------------------------------


def test_displayed_maximum_is_accepted_on_the_largest_row() -> None:
    result = make_result(rows=[{"v": 1.0}, {"v": 5.0}, {"v": 3.0}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=1, column="v")], result
    )

    assert outcome.accepted != ()


def test_displayed_maximum_is_rejected_on_a_non_largest_row() -> None:
    result = make_result(rows=[{"v": 1.0}, {"v": 5.0}, {"v": 3.0}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=0, column="v")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.NOT_AN_EXTREME
    ]


def test_displayed_minimum_is_accepted_on_the_smallest_row() -> None:
    result = make_result(rows=[{"v": 4.0}, {"v": 2.0}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_min", row=1, column="v")], result
    )

    assert outcome.accepted != ()


def test_every_tied_row_may_claim_the_same_extreme() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 5.0}, {"v": 1.0}])

    for row in (0, 1):
        outcome = validate(
            [ExtremeClaim(kind="displayed_max", row=row, column="v")], result
        )
        assert outcome.accepted != (), row


def test_displayed_extreme_ignores_nulls_but_accepts_a_non_null_row() -> None:
    result = make_result(rows=[{"v": None}, {"v": 5.0}, {"v": None}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=1, column="v")], result
    )

    assert outcome.accepted != ()


def test_displayed_extreme_on_a_null_row_is_rejected() -> None:
    result = make_result(rows=[{"v": None}, {"v": 5.0}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=0, column="v")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.NULL_NOT_AN_EXTREME
    ]


def test_displayed_extreme_on_an_all_null_column_is_rejected() -> None:
    result = make_result(rows=[{"v": None}, {"v": None}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=0, column="v")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.NULL_NOT_AN_EXTREME
    ]


def test_displayed_extreme_on_an_empty_result_is_rejected() -> None:
    result = make_result(operation="group_by", rows=[], matched=0)
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=0, column="v")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.ROW_OUT_OF_BOUNDS
    ]


@pytest.mark.parametrize("value", ["a", "b", True])
def test_displayed_extreme_rejects_non_numeric_values(value: object) -> None:
    result = make_result(rows=[{"v": value}, {"v": value}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=0, column="v")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.INCOMPARABLE_VALUES
    ]


def test_displayed_extreme_on_a_missing_column_is_rejected() -> None:
    result = make_result(rows=[{"v": 1.0}])
    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=0, column="nope")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.COLUMN_NOT_FOUND
    ]


# ---------------------------------------------------------------------------
# global extremes: complete result
# ---------------------------------------------------------------------------


def test_global_extreme_on_a_complete_result_uses_all_rows() -> None:
    result = make_result(rows=[{"v": 1.0}, {"v": 9.0}], matched=2, source=2)
    accepted = validate(
        [ExtremeClaim(kind="global_max", row=1, column="v")], result
    )
    rejected = validate(
        [ExtremeClaim(kind="global_max", row=0, column="v")], result
    )

    assert accepted.accepted != ()
    assert [r.reason for r in rejected.rejections] == [
        RejectionReason.NOT_AN_EXTREME
    ]


def test_single_row_complete_result_is_trivially_the_extreme() -> None:
    result = make_result(
        operation="max", rows=[{"max_v": "2024-03-01"}], matched=4, source=4
    )
    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="max_v")], result
    )

    assert outcome.accepted != ()


# ---------------------------------------------------------------------------
# global extremes: truncated result
# ---------------------------------------------------------------------------


def test_truncated_global_extreme_is_accepted_under_the_leading_order() -> None:
    result = make_result(
        rows=[{"sum_v": 3.0}], matched=3, source=3, truncated=True
    )
    ordering = (OrderTerm(column="sum_v", direction="desc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="sum_v")], result, ordering
    )

    assert outcome.accepted != ()


def test_truncated_global_extreme_without_ordering_is_rejected() -> None:
    result = make_result(rows=[{"sum_v": 3.0}], matched=3, truncated=True)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="sum_v")], result
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
    ]


def test_truncated_global_maximum_under_ascending_order_is_rejected() -> None:
    result = make_result(rows=[{"sum_v": 3.0}], matched=3, truncated=True)
    ordering = (OrderTerm(column="sum_v", direction="asc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="sum_v")], result, ordering
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_DIRECTION_MISMATCH
    ]


def test_truncated_global_minimum_under_descending_order_is_rejected() -> None:
    result = make_result(rows=[{"sum_v": 3.0}], matched=3, truncated=True)
    ordering = (OrderTerm(column="sum_v", direction="desc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_min", row=0, column="sum_v")], result, ordering
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_DIRECTION_MISMATCH
    ]


def test_truncated_global_extreme_rejects_a_non_leading_column() -> None:
    """A caller-supplied sort replaces the default ranking entirely."""

    result = make_result(
        operation="top_n",
        rows=[{"region": "a", "count": 2, "sum_v": 3.0}],
        matched=3,
        truncated=True,
        group_by=("region",),
    )
    ordering = (
        OrderTerm(column="count", direction="desc"),
        OrderTerm(column="region", direction="asc"),
    )

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="sum_v")], result, ordering
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
    ]


def test_truncated_global_extreme_only_applies_to_row_zero() -> None:
    result = make_result(
        rows=[{"sum_v": 9.0}, {"sum_v": 8.0}], matched=5, truncated=True
    )
    ordering = (OrderTerm(column="sum_v", direction="desc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=1, column="sum_v")], result, ordering
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
    ]


def test_truncated_global_extreme_rejects_a_null_first_row() -> None:
    result = make_result(rows=[{"sum_v": None}], matched=3, truncated=True)
    ordering = (OrderTerm(column="sum_v", direction="desc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="sum_v")], result, ordering
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.NULL_NOT_AN_EXTREME
    ]


def test_single_row_truncated_global_extreme_needs_the_leading_column() -> None:
    """A one-row truncated result is not evidence of a global extreme on its own."""

    result = make_result(
        operation="top_n",
        rows=[{"region": "a", "sum_v": 3.0}],
        matched=4,
        truncated=True,
        group_by=("region",),
    )
    wrong_column = (OrderTerm(column="region", direction="asc"),)
    wrong_direction = (OrderTerm(column="sum_v", direction="asc"),)

    for ordering, expected in (
        (wrong_column, RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER),
        (wrong_direction, RejectionReason.GLOBAL_DIRECTION_MISMATCH),
    ):
        outcome = validate(
            [ExtremeClaim(kind="global_max", row=0, column="sum_v")],
            result,
            ordering,
        )
        assert [r.reason for r in outcome.rejections] == [expected]


def test_single_row_truncated_global_extreme_accepts_a_non_numeric_value() -> None:
    """The ordering proves the extreme; no comparison is performed."""

    result = make_result(
        operation="top_n",
        rows=[{"region": "north", "max_d": "2024-03-01"}],
        matched=4,
        truncated=True,
        group_by=("region",),
    )
    ordering = (OrderTerm(column="max_d", direction="desc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="max_d")], result, ordering
    )

    assert outcome.accepted != ()


def test_global_extreme_on_a_group_key_is_rejected() -> None:
    result = make_result(
        operation="top_n",
        rows=[{"region": "a", "sum_v": 3.0}],
        matched=3,
        truncated=True,
        group_by=("region",),
    )
    ordering = (OrderTerm(column="region", direction="asc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_min", row=0, column="region")], result, ordering
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_ON_GROUP_KEY
    ]


def test_global_extreme_on_a_date_bucket_key_is_rejected() -> None:
    result = make_result(
        operation="group_by",
        rows=[{"order_date_month": "2024-01-01T00:00:00", "sum_v": 1.0}],
        matched=3,
        group_by=(),
        date_grouping=DateGrouping(column="order_date", granularity="month"),
    )
    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="order_date_month")],
        result,
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.GLOBAL_ON_GROUP_KEY
    ]


# ---------------------------------------------------------------------------
# counts and filters
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field", ["source_row_count", "matched_row_count", "result_row_count"]
)
def test_every_count_field_is_accepted(field: str) -> None:
    result = make_result(rows=[{"v": 1.0}], matched=1, source=4)
    outcome = validate([CountClaim(kind="count", field=field)], result)

    assert outcome.accepted != ()


def test_filter_claim_on_an_applied_filter_is_accepted() -> None:
    result = make_result(rows=[{"v": 1.0}], filters=(("region", "eq"),))
    outcome = validate([FilterClaim(kind="filter", index=0)], result)

    assert outcome.accepted != ()


def test_filter_claim_past_the_applied_filters_is_rejected() -> None:
    result = make_result(rows=[{"v": 1.0}], filters=(("region", "eq"),))
    outcome = validate([FilterClaim(kind="filter", index=1)], result)

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.FILTER_INDEX_OUT_OF_BOUNDS
    ]


def test_filter_claim_with_an_unknown_operator_is_rejected() -> None:
    result = make_result(rows=[{"v": 1.0}], filters=(("region", "regex"),))
    outcome = validate([FilterClaim(kind="filter", index=0)], result)

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.UNSUPPORTED_OPERATOR
    ]


# ---------------------------------------------------------------------------
# validation bookkeeping
# ---------------------------------------------------------------------------


def test_every_claim_is_accounted_for_exactly_once() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}])
    claims = [
        CellClaim(kind="cell", row=0, column="v"),
        CellClaim(kind="cell", row=9, column="v"),
        CountClaim(kind="count", field="result_row_count"),
        ExtremeClaim(kind="displayed_max", row=0, column="v"),
    ]

    outcome = validate(claims, result)

    assert len(outcome.accepted) + len(outcome.rejections) == len(claims)
    assert [r.position for r in outcome.rejections] == [1]


def test_rejections_carry_no_claim_content() -> None:
    result = make_result(rows=[{"v": 1.0}])
    outcome = validate([CellClaim(kind="cell", row=0, column="secret")], result)

    rejection = outcome.rejections[0]
    assert rejection.kind == "cell"
    assert rejection.reason is RejectionReason.COLUMN_NOT_FOUND
    assert "secret" not in repr(rejection)
    assert "1.0" not in repr(rejection)


def test_validation_reports_the_truncation_flag() -> None:
    claim = CountClaim(kind="count", field="result_row_count")
    complete = make_result(rows=[{"v": 1.0}], matched=1)
    truncated = make_result(rows=[{"v": 1.0}], matched=3, truncated=True)

    assert validate([claim], complete).result_truncated is False
    assert validate([claim], truncated).result_truncated is True


# ---------------------------------------------------------------------------
# effective ordering (integration with the compiler)
# ---------------------------------------------------------------------------

_ORDERING_FRAME = pd.DataFrame(
    {
        "region": pd.Series(["north", "south"], dtype="string"),
        "amount": pd.Series([1.0, 2.0], dtype="float64"),
        "order_date": pd.to_datetime(["2024-01-01", "2024-02-01"]),
    }
)


@pytest.mark.parametrize(
    "plan",
    [
        AnalysisPlan(
            operation="top_n",
            group_by=["region"],
            aggregations=[{"function": "sum", "column": "amount"}],
            limit=2,
        ),
        AnalysisPlan(
            operation="top_n",
            group_by=["region"],
            aggregations=[{"function": "sum", "column": "amount"}],
            sort=[{"column": "region", "direction": "desc"}],
        ),
        AnalysisPlan(
            operation="group_by",
            group_by=["region"],
            aggregations=[{"function": "count", "column": None}],
        ),
        AnalysisPlan(
            operation="group_by",
            group_by=["region"],
            date_grouping={"column": "order_date", "granularity": "month"},
            aggregations=[{"function": "max", "column": "amount"}],
        ),
        AnalysisPlan(operation="sum", column="amount"),
    ],
)
def test_effective_ordering_matches_the_compiled_query(plan: AnalysisPlan) -> None:
    compiled = compile_plan(plan, describe_columns(_ORDERING_FRAME))

    structured = [(term.column, term.direction) for term in effective_ordering(plan)]

    assert structured == list(compiled.order_by)


def test_caller_sort_replaces_the_default_top_n_ranking() -> None:
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        sort=[{"column": "region", "direction": "asc"}],
    )

    terms = effective_ordering(plan)

    assert terms[0] == OrderTerm(column="region", direction="asc")
    assert all(term.column != "sum_amount" for term in terms)


def test_default_top_n_ranking_leads_with_the_first_aggregate() -> None:
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
    )

    terms = effective_ordering(plan)

    assert terms[0] == OrderTerm(column="sum_amount", direction="desc")
    assert terms[1] == OrderTerm(column="region", direction="asc")


# ---------------------------------------------------------------------------
# unrenderable values: the single-row shortcut must not bypass the type check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["displayed_max", "global_max"])
@pytest.mark.parametrize("value", [[1, 2], {"a": 1}])
def test_single_row_extreme_rejects_a_container_value(
    kind: str, value: object
) -> None:
    """A one-row result proves the extreme, but not that the value is showable."""

    result = make_result(operation="max", rows=[{"v": value}], matched=1, source=1)

    outcome = validate([ExtremeClaim(kind=kind, row=0, column="v")], result)

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.UNSUPPORTED_VALUE_TYPE
    ]


@pytest.mark.parametrize("value", [[1, 2], {"a": 1}])
def test_single_row_truncated_extreme_rejects_a_container_value(value: object) -> None:
    result = make_result(
        operation="top_n",
        rows=[{"v": value}],
        matched=3,
        truncated=True,
        group_by=("g",),
    )
    ordering = (OrderTerm(column="v", direction="desc"),)

    outcome = validate(
        [ExtremeClaim(kind="global_max", row=0, column="v")], result, ordering
    )

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.UNSUPPORTED_VALUE_TYPE
    ]


def test_a_container_in_the_claimed_row_is_rejected_before_comparison() -> None:
    result = make_result(rows=[{"v": 1.0}, {"v": [1, 2]}], matched=2, source=2)

    outcome = validate([ExtremeClaim(kind="global_max", row=1, column="v")], result)

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.UNSUPPORTED_VALUE_TYPE
    ]


def test_a_renderable_value_still_uses_the_single_row_shortcut() -> None:
    """The fix narrows the shortcut rather than removing it."""

    result = make_result(
        operation="max", rows=[{"v": "2024-03-01"}], matched=4, source=4
    )

    outcome = validate([ExtremeClaim(kind="global_max", row=0, column="v")], result)

    assert outcome.accepted != ()


# ---------------------------------------------------------------------------
# statement budget: a dropped claim leaves a record
# ---------------------------------------------------------------------------


def test_a_statement_over_the_cap_is_rejected_with_a_record(monkeypatch) -> None:
    monkeypatch.setattr(formatting, "MAX_STATEMENT_CHARS", 10)
    result = make_result(rows=[{"v": 5.0}])

    outcome = validate([CellClaim(kind="cell", row=0, column="v")], result)

    assert outcome.accepted == ()
    assert [(r.position, r.kind, r.reason) for r in outcome.rejections] == [
        (0, "cell", RejectionReason.STATEMENT_TOO_LONG)
    ]


def test_the_cap_rejection_keeps_every_claim_accounted_for(monkeypatch) -> None:
    monkeypatch.setattr(formatting, "MAX_STATEMENT_CHARS", 20)
    result = make_result(rows=[{"v": 5.0}], matched=1, source=1)
    claims = [
        CellClaim(kind="cell", row=0, column="v"),
        CountClaim(kind="count", field="source_row_count"),
    ]

    outcome = validate(claims, result)

    assert len(outcome.accepted) + len(outcome.rejections) == len(claims)
    assert [r.position for r in outcome.rejections] == [1]
    assert outcome.rejections[0].reason is RejectionReason.STATEMENT_TOO_LONG


# ---------------------------------------------------------------------------
# payload exposure: the payload is an enforcement boundary, not advice
# ---------------------------------------------------------------------------


def test_a_claim_on_an_exposed_coordinate_is_accepted() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2, source=2)
    payload = payload_of((0, {"v": 5.0}), (1, {"v": 1.0}))

    outcome = validate(
        [CellClaim(kind="cell", row=1, column="v")], result, payload=payload
    )

    assert outcome.accepted != ()
    assert outcome.rejections == ()


def test_a_claim_on_an_omitted_row_is_rejected() -> None:
    """Row 1 exists in the result, but the payload never exposed it."""

    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2, source=2)
    payload = payload_of((0, {"v": 5.0}))

    outcome = validate(
        [CellClaim(kind="cell", row=1, column="v")], result, payload=payload
    )

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.ROW_NOT_IN_PAYLOAD
    ]


def test_an_extreme_claim_on_an_omitted_row_is_rejected() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2, source=2)
    payload = payload_of((0, {"v": 5.0}))

    outcome = validate(
        [ExtremeClaim(kind="displayed_max", row=1, column="v")],
        result,
        payload=payload,
    )

    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.ROW_NOT_IN_PAYLOAD
    ]


def test_a_claim_on_a_column_the_payload_did_not_show_is_rejected() -> None:
    """The result row has both columns; the payload projected only one."""

    result = make_result(rows=[{"v": 5.0, "w": 2.0}], matched=1, source=1)
    payload = payload_of((0, {"v": 5.0}))

    outcome = validate(
        [CellClaim(kind="cell", row=0, column="w")], result, payload=payload
    )

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.COLUMN_NOT_IN_PAYLOAD
    ]


def test_a_payload_with_no_rows_rejects_every_row_claim() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2, source=2)

    outcome = validate(
        [
            CellClaim(kind="cell", row=0, column="v"),
            ExtremeClaim(kind="displayed_max", row=0, column="v"),
            ExtremeClaim(kind="displayed_min", row=1, column="v"),
        ],
        result,
        payload={"rows": []},
    )

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.ROW_NOT_IN_PAYLOAD,
        RejectionReason.ROW_NOT_IN_PAYLOAD,
        RejectionReason.ROW_NOT_IN_PAYLOAD,
    ]


def test_the_payload_gate_leaves_global_ordering_validation_intact() -> None:
    result = make_result(
        rows=[{"sum_v": 9.0}, {"sum_v": 8.0}], matched=5, truncated=True
    )
    payload = payload_of((0, {"sum_v": 9.0}), (1, {"sum_v": 8.0}))
    claim = ExtremeClaim(kind="global_max", row=0, column="sum_v")

    accepted = validate(
        [claim], result, (OrderTerm(column="sum_v", direction="desc"),), payload=payload
    )
    wrong_direction = validate(
        [claim], result, (OrderTerm(column="sum_v", direction="asc"),), payload=payload
    )
    no_ordering = validate([claim], result, (), payload=payload)

    assert accepted.accepted != ()
    assert [r.reason for r in wrong_direction.rejections] == [
        RejectionReason.GLOBAL_DIRECTION_MISMATCH
    ]
    assert [r.reason for r in no_ordering.rejections] == [
        RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
    ]


def test_count_claims_are_not_gated_by_the_payload() -> None:
    result = make_result(rows=[{"v": 1.0}], matched=4, source=6)

    outcome = validate(
        [CountClaim(kind="count", field="matched_row_count")],
        result,
        payload={"rows": []},
    )

    assert outcome.accepted != ()


def test_filter_claims_are_not_gated_by_the_payload() -> None:
    result = make_result(rows=[{"v": 1.0}], filters=(("region", "eq"),))

    outcome = validate(
        [FilterClaim(kind="filter", index=0)], result, payload={"rows": []}
    )

    assert outcome.accepted != ()


def test_without_a_payload_coordinate_validation_is_unchanged() -> None:
    """The gate is opt-in; Step 9 callers see exactly the old behaviour."""

    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2, source=2)

    outcome = validate([CellClaim(kind="cell", row=1, column="v")], result)

    assert outcome.accepted != ()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"rows": "nope"},
        {"rows": None},
        {"rows": [{"row": "0", "values": {"v": 1}}]},
        {"rows": [{"values": {"v": 1}}]},
        {"rows": [{"row": 0, "values": "nope"}]},
        {"rows": [{"row": True, "values": {"v": 1}}]},
    ],
)
def test_a_malformed_payload_exposes_nothing(payload: dict[str, object]) -> None:
    result = make_result(rows=[{"v": 5.0}])

    outcome = validate(
        [CellClaim(kind="cell", row=0, column="v")], result, payload=payload
    )

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.ROW_NOT_IN_PAYLOAD
    ]


def test_the_payload_gate_reports_each_claim_position() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2, source=2)
    payload = payload_of((0, {"v": 5.0}))
    claims = [
        CellClaim(kind="cell", row=0, column="v"),
        CellClaim(kind="cell", row=1, column="v"),
    ]

    outcome = validate(claims, result, payload=payload)

    assert len(outcome.accepted) + len(outcome.rejections) == len(claims)
    assert [r.position for r in outcome.rejections] == [1]
    assert outcome.rejections[0].kind == "cell"


@pytest.mark.parametrize("truncated", [False, True])
def test_partial_payload_cannot_establish_global_even_with_ordering(truncated) -> None:
    result = make_result(
        rows=[{"v": 9.0}, {"v": 8.0}], matched=5, source=5, truncated=truncated
    )
    claim = ExtremeClaim(kind="global_max", row=0, column="v")
    outcome = validate(
        [claim], result, (OrderTerm(column="v", direction="desc"),),
        payload=payload_of((0, {"v": 9.0})),
    )
    assert outcome.accepted == ()
    assert outcome.rejections[0].reason is (
        RejectionReason.GLOBAL_REQUIRES_COMPLETE_PAYLOAD
    )


def test_payload_columns_are_an_enforcement_boundary() -> None:
    result = make_result(rows=[{"v": 5.0, "hidden": 2.0}])
    payload = payload_of((0, {"v": 5.0, "hidden": 2.0}))
    payload["columns"] = ["v"]
    outcome = validate(
        [CellClaim(kind="cell", row=0, column="hidden")], result, payload=payload
    )
    assert outcome.rejections[0].reason is RejectionReason.COLUMN_NOT_IN_PAYLOAD


def test_withheld_policy_overrides_any_accidentally_present_rows() -> None:
    result = make_result(rows=[{"v": 5.0}])
    payload = payload_of((0, {"v": 5.0}))
    payload["aggregates_shared"] = False
    outcome = validate(
        [CellClaim(kind="cell", row=0, column="v")], result, payload=payload
    )
    assert outcome.rejections[0].reason is RejectionReason.ROW_NOT_IN_PAYLOAD


@pytest.mark.parametrize("bad", [
    {"rows": [{"row": 0, "values": {1: 5.0}}]},
    {"rows": [{"row": 0, "values": {"v": 5.0}}], "columns": [1]},
    {"rows": [{"row": 0, "values": {"v": 5.0}}] * 2},
])
def test_ambiguous_payload_coordinates_fail_closed(bad) -> None:
    result = make_result(rows=[{"v": 5.0}])
    outcome = validate(
        [CellClaim(kind="cell", row=0, column="v")], result, payload=bad
    )
    assert outcome.accepted == ()

