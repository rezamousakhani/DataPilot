"""Deterministic formatting, statement templates, fallback, and the budget.

The budget tests are the point of this file: they assert that the worst case
the contract permits still fits, so a valid draft can never fail
``RenderedExplanation`` validation at runtime.
"""

from __future__ import annotations

import unicodedata

import pandas as pd
import pytest
from pydantic import ValidationError

from datapilot.ai import explanation
from datapilot.ai.explanation import (
    HEADER,
    ClaimValidation,
    Rejection,
    RejectionReason,
    _assemble,
    _render,
    explain,
    render_fallback,
    validate_claims,
)
from datapilot.ai.formatting import (
    ELLIPSIS,
    MAX_DISPLAYED_STRING_CHARS,
    MAX_STATEMENT_CHARS,
    NO_VALUE,
    UnsupportedValueError,
    format_column_label,
    format_value,
    is_renderable_scalar,
    sanitize_text,
    statement_within_cap,
)
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.compiler import OrderTerm, effective_ordering
from datapilot.analysis.results import (
    AnalysisResult,
    AppliedFilter,
    ExecutionMetadata,
)
from datapilot.core.settings import Settings
from datapilot.schemas.explanation import (
    CellClaim,
    CountClaim,
    ExplanationDraft,
    ExtremeClaim,
    FilterClaim,
    MAX_EXPLANATION_TEXT_CHARS,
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
    filters: tuple[tuple[str, str], ...] = (),
) -> AnalysisResult:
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
        date_grouping=None,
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


def render_count(result: AnalysisResult, field: str = "result_row_count") -> str:
    draft = ExplanationDraft(claims=[CountClaim(kind="count", field=field)])
    return explain(draft, result).text


def body_lines(text: str) -> list[str]:
    return text.split("\n")[1:]


# ---------------------------------------------------------------------------
# formatting: scalars
# ---------------------------------------------------------------------------


def test_null_renders_as_an_explicit_no_value_token() -> None:
    assert format_value(None) == NO_VALUE
    assert NO_VALUE.isalpha() is False


def test_booleans_render_as_words_not_digits() -> None:
    assert format_value(True) == "true"
    assert format_value(False) == "false"


@pytest.mark.parametrize("value", [0, 7, -7, 10**18, -(2**63)])
def test_integers_render_as_plain_digits(value: int) -> None:
    assert format_value(value) == str(value)


def test_integral_floats_drop_the_fractional_part() -> None:
    assert format_value(500.0) == "500"
    assert format_value(-0.0) == "0"


def test_floats_keep_their_shortest_round_trip_form() -> None:
    assert format_value(0.1 + 0.2) == repr(0.1 + 0.2)
    assert format_value(0.5) == "0.5"


def test_very_large_floats_do_not_expand_into_digits() -> None:
    assert format_value(1e300) == repr(1e300)
    assert len(format_value(-1.7976931348623157e308)) <= 24


def test_strings_are_quoted_and_inner_quotes_are_doubled() -> None:
    assert format_value("south") == '"south"'
    assert format_value('a"b') == '"a""b"'


def test_long_strings_are_capped_including_quotes_and_ellipsis() -> None:
    token = format_value("x" * 500)

    assert len(token) == MAX_DISPLAYED_STRING_CHARS
    assert token.startswith('"')
    assert token.endswith(f'{ELLIPSIS}"')


def test_a_string_at_the_cap_is_not_shortened() -> None:
    token = format_value("y" * 118)

    assert len(token) == MAX_DISPLAYED_STRING_CHARS
    assert ELLIPSIS not in token


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("a\nb", "a b"),
        ("a\tb", "a b"),
        ("a\r\nb", "a b"),
        ("a\u2028b", "a b"),
        ("a\u200bb", "a b"),
        ("a\x00b", "a b"),
        ("  padded  ", "padded"),
        ("a   b", "a b"),
    ],
)
def test_invisible_characters_are_normalised(raw: str, expected: str) -> None:
    assert sanitize_text(raw) == expected


def test_decimal_is_rendered_exactly_even_though_it_cannot_arrive() -> None:
    from decimal import Decimal

    assert format_value(Decimal("1.5")) == "1.5"


def test_non_finite_floats_are_rejected() -> None:
    with pytest.raises(UnsupportedValueError):
        format_value(float("nan"))
    with pytest.raises(UnsupportedValueError):
        format_value(float("inf"))


@pytest.mark.parametrize("value", [[1, 2], {"a": 1}, object()])
def test_containers_are_not_renderable(value: object) -> None:
    assert is_renderable_scalar(value) is False
    with pytest.raises(UnsupportedValueError):
        format_value(value)


def test_column_labels_are_quoted_and_never_truncated() -> None:
    assert format_column_label("region") == '"region"'
    assert format_column_label('we"ird') == '"we""ird"'

    long_name = "c" * 256
    assert format_column_label(long_name) == f'"{long_name}"'


def test_statement_cap_helper() -> None:
    assert statement_within_cap("x" * MAX_STATEMENT_CHARS) is True
    assert statement_within_cap("x" * (MAX_STATEMENT_CHARS + 1)) is False


# ---------------------------------------------------------------------------
# statement templates
# ---------------------------------------------------------------------------


def test_cell_statement_names_the_row_and_the_value() -> None:
    result = make_result(operation="count_rows", rows=[{"row_count": 5}], matched=5)
    draft = ExplanationDraft(
        claims=[CellClaim(kind="cell", row=0, column="row_count")]
    )

    assert body_lines(explain(draft, result).text) == [
        '"row_count" in row 0 is 5.'
    ]


def test_cell_statement_renders_null_explicitly() -> None:
    result = make_result(rows=[{"v": None}])
    draft = ExplanationDraft(claims=[CellClaim(kind="cell", row=0, column="v")])

    assert body_lines(explain(draft, result).text) == ['"v" in row 0 is no value.']


@pytest.mark.parametrize(
    "kind, suffix",
    [
        ("displayed_max", " is the largest displayed value: "),
        ("displayed_min", " is the smallest displayed value: "),
        ("global_max", " is the largest value overall: "),
        ("global_min", " is the smallest value overall: "),
    ],
)
def test_extreme_statement_uses_the_kind_specific_suffix(
    kind: str, suffix: str
) -> None:
    result = make_result(rows=[{"v": 5.0}])
    draft = ExplanationDraft(claims=[ExtremeClaim(kind=kind, row=0, column="v")])

    assert body_lines(explain(draft, result).text) == [f'"v"{suffix}5.']


def test_filter_statement_never_reveals_the_bound_value() -> None:
    result = make_result(rows=[{"v": 1.0}], filters=(("region", "gte"),))
    draft = ExplanationDraft(claims=[FilterClaim(kind="filter", index=0)])

    text = explain(draft, result).text

    assert body_lines(text) == [
        'A filter was applied to "region" using is greater than or equal to.'
    ]
    assert "1.0" not in text


# ---------------------------------------------------------------------------
# count templates
# ---------------------------------------------------------------------------


def test_source_row_count_is_always_the_stored_total() -> None:
    result = make_result(rows=[{"v": 1.0}], matched=4, source=6)

    assert render_count(result, "source_row_count") == (
        f"{HEADER}\nThe stored dataset contains 6 rows."
    )


def test_matched_row_count_without_filters_reports_every_row_included() -> None:
    result = make_result(rows=[{"v": 1.0}], matched=6, source=6)

    assert body_lines(render_count(result, "matched_row_count")) == [
        "All 6 stored rows were included."
    ]


def test_matched_row_count_with_no_match_is_stated_explicitly() -> None:
    result = make_result(rows=[], matched=0, source=6, filters=(("v", "gt"),))

    assert body_lines(render_count(result, "matched_row_count")) == [
        "No stored rows matched the filters; the dataset contains 6 rows."
    ]


def test_matched_row_count_when_every_row_matches() -> None:
    result = make_result(
        rows=[{"v": 1.0}], matched=6, source=6, filters=(("v", "gt"),)
    )

    assert body_lines(render_count(result, "matched_row_count")) == [
        "All 6 stored rows matched the filters."
    ]


def test_matched_row_count_when_some_rows_match() -> None:
    result = make_result(
        rows=[{"v": 1.0}], matched=4, source=6, filters=(("v", "gt"),)
    )

    assert body_lines(render_count(result, "matched_row_count")) == [
        "4 of 6 stored rows matched the filters."
    ]


@pytest.mark.parametrize(
    "rows, matched, truncated, expected",
    [
        (
            [{"g": "a"}, {"g": "b"}, {"g": "c"}],
            6,
            False,
            "The analysis grouped the matching rows into 3 groups.",
        ),
        (
            [{"g": "a"}],
            6,
            False,
            "The analysis grouped the matching rows into a single group.",
        ),
        (
            [{"g": "a"}, {"g": "b"}],
            6,
            True,
            "The analysis returned the first 2 groups; the total number of "
            "groups is not known.",
        ),
        (
            [{"g": "a"}],
            6,
            True,
            "The analysis returned the first group; the total number of groups "
            "is not known.",
        ),
        (
            [],
            0,
            False,
            "The analysis produced no groups because no rows matched.",
        ),
    ],
)
def test_grouped_result_row_count_never_implies_a_total(
    rows: list[dict[str, object]],
    matched: int,
    truncated: bool,
    expected: str,
) -> None:
    result = make_result(
        operation="top_n",
        rows=rows,
        matched=matched,
        source=6,
        truncated=truncated,
        group_by=("g",),
    )

    # A truncated result appends a truncation notice as a second line.
    assert body_lines(render_count(result))[0] == expected


@pytest.mark.parametrize(
    "rows, matched, truncated, expected",
    [
        (
            [{"column": "a"}, {"column": "b"}, {"column": "c"}],
            6,
            False,
            "Null counts were produced for 3 columns.",
        ),
        (
            [{"column": "a"}],
            6,
            False,
            "Null counts were produced for a single column.",
        ),
        (
            [{"column": "a"}, {"column": "b"}],
            6,
            True,
            "Null counts were produced for the first 2 columns; the total "
            "number of columns is not known.",
        ),
        (
            [{"column": "a"}],
            6,
            True,
            "Null counts were produced for the first column; the total number "
            "of columns is not known.",
        ),
    ],
)
def test_missing_value_counts_are_labelled_as_columns(
    rows: list[dict[str, object]],
    matched: int,
    truncated: bool,
    expected: str,
) -> None:
    result = make_result(
        operation="missing_values",
        rows=rows,
        matched=matched,
        source=6,
        truncated=truncated,
    )

    assert body_lines(render_count(result))[0] == expected


def test_missing_values_with_no_match_never_implies_clean_data() -> None:
    """The counts are all zero only because nothing was counted."""

    result = make_result(
        operation="missing_values",
        rows=[{"column": "a"}, {"column": "b"}, {"column": "c"}],
        matched=0,
        source=6,
    )

    assert body_lines(render_count(result)) == [
        "Null counts were reported for 3 columns, but no rows matched the "
        "analysis."
    ]


def test_missing_values_single_column_with_no_match() -> None:
    result = make_result(
        operation="missing_values",
        rows=[{"column": "a"}],
        matched=0,
        source=6,
    )

    assert body_lines(render_count(result)) == [
        "Null counts were reported for a single column, but no rows matched "
        "the analysis."
    ]


@pytest.mark.parametrize(
    "operation, matched, expected",
    [
        ("count_rows", 6, "The analysis returned a single result row."),
        ("sum", 6, "The analysis returned a single result row."),
        (
            "sum",
            0,
            "The analysis returned a single result row, but no rows matched.",
        ),
    ],
)
def test_aggregate_result_row_count_is_always_one_row(
    operation: str, matched: int, expected: str
) -> None:
    result = make_result(
        operation=operation, rows=[{"v": None}], matched=matched, source=6
    )

    assert body_lines(render_count(result)) == [expected]


# ---------------------------------------------------------------------------
# truncation notice
# ---------------------------------------------------------------------------


def test_truncated_result_states_the_limit_and_the_shown_rows() -> None:
    result = make_result(
        operation="top_n",
        rows=[{"g": "a"}, {"g": "b"}],
        matched=6,
        truncated=True,
        group_by=("g",),
    )
    draft = ExplanationDraft(claims=[CountClaim(kind="count", field="result_row_count")])

    assert explain(draft, result).text.endswith(
        "The result was limited to 2 rows; only the first 2 are shown."
    )


def test_single_row_truncation_uses_a_grammatical_notice() -> None:
    result = make_result(
        operation="top_n",
        rows=[{"g": "a"}],
        matched=6,
        truncated=True,
        group_by=("g",),
    )
    draft = ExplanationDraft(claims=[CountClaim(kind="count", field="result_row_count")])

    assert explain(draft, result).text.endswith(
        "The result was limited to a single row; only that row is shown."
    )


def test_a_complete_result_carries_no_truncation_notice() -> None:
    result = make_result(rows=[{"v": 1.0}], matched=1)
    draft = ExplanationDraft(claims=[CountClaim(kind="count", field="result_row_count")])

    assert "limited" not in explain(draft, result).text


# ---------------------------------------------------------------------------
# fallback
# ---------------------------------------------------------------------------


def test_fallback_for_an_empty_match() -> None:
    result = make_result(rows=[], matched=0, source=6)

    explanation = render_fallback(result)

    assert explanation.text == (
        f"{HEADER}\nNo rows matched the analysis. The stored dataset contains "
        "6 rows."
    )
    assert explanation.source == "deterministic_fallback"
    assert explanation.claims == []
    assert explanation.verified is True


@pytest.mark.parametrize(
    "operation, rows, matched, truncated, expected",
    [
        (
            "group_by",
            [{"g": "a"}, {"g": "b"}, {"g": "c"}],
            4,
            False,
            "4 of 6 stored rows were grouped into 3 groups.",
        ),
        (
            "group_by",
            [{"g": "a"}, {"g": "b"}, {"g": "c"}],
            6,
            False,
            "All 6 stored rows were grouped into 3 groups.",
        ),
        (
            "top_n",
            [{"g": "a"}],
            4,
            True,
            "4 of 6 stored rows were grouped; the first group is shown and the "
            "total is not known.",
        ),
        (
            "missing_values",
            [{"column": "a"}, {"column": "b"}],
            4,
            False,
            "Null counts were produced for 2 columns over 4 of 6 stored rows.",
        ),
        (
            "missing_values",
            [{"column": "a"}, {"column": "b"}],
            6,
            False,
            "Null counts were produced for 2 columns over all 6 stored rows.",
        ),
        (
            "count_rows",
            [{"row_count": 4}],
            4,
            False,
            "The analysis was computed over 4 of 6 stored rows.",
        ),
    ],
)
def test_fallback_describes_each_operation_family(
    operation: str,
    rows: list[dict[str, object]],
    matched: int,
    truncated: bool,
    expected: str,
) -> None:
    result = make_result(
        operation=operation,
        rows=rows,
        matched=matched,
        source=6,
        truncated=truncated,
        group_by=("g",) if operation in {"group_by", "top_n"} else (),
    )

    assert body_lines(render_fallback(result).text) == [expected]


def test_fallback_never_implies_an_ai_authored_answer() -> None:
    result = make_result(rows=[], matched=0, source=6)

    text = render_fallback(result).text.lower()

    for forbidden in ("the model", "as an ai", "generated", "i found"):
        assert forbidden not in text


def test_explain_returns_fallback_when_every_claim_is_rejected() -> None:
    result = make_result(rows=[{"v": 1.0}], matched=1)
    draft = ExplanationDraft(
        claims=[CellClaim(kind="cell", row=9, column="v")]
    )

    explanation = explain(draft, result)

    assert explanation.source == "deterministic_fallback"
    assert explanation.claims == []


def test_a_validation_with_no_accepted_claims_reports_it() -> None:
    validation = ClaimValidation(
        accepted=(),
        rejections=(
            Rejection(
                position=0,
                kind="cell",
                reason=RejectionReason.COLUMN_NOT_FOUND,
            ),
        ),
        result_truncated=False,
    )

    assert validation.has_accepted is False
    assert validation.all_rejected is True


# ---------------------------------------------------------------------------
# budget proof
# ---------------------------------------------------------------------------

_WORST_COLUMN = "c" * 256
_WORST_ROWS = [{_WORST_COLUMN: "x" * 500}]


def _worst_case_result(*, truncated: bool) -> AnalysisResult:
    return make_result(
        operation="max",
        rows=_WORST_ROWS,
        matched=4,
        source=4,
        truncated=truncated,
    )


def _worst_case_draft() -> ExplanationDraft:
    claim = ExtremeClaim(kind="displayed_min", row=0, column=_WORST_COLUMN)
    return ExplanationDraft(claims=[claim] * 8)


@pytest.mark.parametrize("truncated", [False, True])
def test_worst_case_eight_claims_fit_every_limit(truncated: bool) -> None:
    result = _worst_case_result(truncated=truncated)

    explanation = explain(_worst_case_draft(), result)
    lines = explanation.text.split("\n")

    assert len(explanation.claims) == 8
    assert all(statement_within_cap(line) for line in lines[1:])
    assert len(explanation.text) <= MAX_EXPLANATION_TEXT_CHARS
    assert len(explanation.text) <= 4000


def test_worst_case_statement_length_matches_the_proof() -> None:
    """413 characters: 258 label + 34 suffix + 120 value + 1 stop."""

    result = _worst_case_result(truncated=False)
    explanation = explain(_worst_case_draft(), result)

    assert len(body_lines(explanation.text)[0]) == 413


def test_worst_case_text_length_matches_the_proof() -> None:
    """header + newline + eight 413-char statements + separators + notice.

    The notice here is the singular form (63 chars); the plural form tops out
    at 67 with four-digit counts, which is still inside the margin.
    """

    result = _worst_case_result(truncated=True)
    explanation = explain(_worst_case_draft(), result)

    assert len(explanation.text) == 16 + 1 + 8 * 413 + 8 + 63
    assert len(explanation.text) <= 4000


def test_count_statements_are_far_inside_the_budget() -> None:
    result = make_result(
        operation="missing_values",
        rows=[{"column": "a"}],
        matched=4,
        source=6,
        truncated=True,
    )
    draft = ExplanationDraft(claims=[CountClaim(kind="count", field="result_row_count")])

    statement = body_lines(explain(draft, result).text)[0]

    assert len(statement) <= 157


# ---------------------------------------------------------------------------
# assembly: claims and text stay in step
# ---------------------------------------------------------------------------


def test_assembly_keeps_whole_statements_only() -> None:
    statements = ["a" * 200, "b" * 200, "c" * 200]

    text, kept = _assemble(statements, "", max_chars=500)

    assert kept == 2
    assert text.split("\n")[0] == HEADER
    assert text.count("\n") == 2


def test_assembly_returns_nothing_when_no_statement_fits() -> None:
    text, kept = _assemble(["x" * 400], "", max_chars=100)

    assert kept == 0
    assert text == HEADER


def test_budget_drop_removes_the_claim_with_its_statement() -> None:
    result = _worst_case_result(truncated=False)
    validation = validate_claims(_worst_case_draft(), result)

    explanation = _render(validation, result, max_chars=500)

    assert len(explanation.claims) == 1
    assert explanation.text.count("\n") == 1
    assert explanation.source == "ai_assisted"


def test_budget_drop_to_nothing_returns_the_fallback() -> None:
    result = _worst_case_result(truncated=False)
    validation = validate_claims(_worst_case_draft(), result)

    explanation = _render(validation, result, max_chars=100)

    assert explanation.source == "deterministic_fallback"
    assert explanation.claims == []


def test_claims_match_the_rendered_statements_exactly() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2)
    draft = ExplanationDraft(
        claims=[
            CellClaim(kind="cell", row=0, column="v"),
            ExtremeClaim(kind="displayed_max", row=0, column="v"),
            ExtremeClaim(kind="displayed_min", row=1, column="v"),
        ]
    )

    explanation = explain(draft, result)

    assert len(explanation.claims) == len(body_lines(explanation.text))
    assert explanation.claims == draft.claims


def test_rendering_is_byte_identical_across_runs() -> None:
    result = make_result(rows=[{"v": 5.0}, {"v": 1.0}], matched=2)
    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="displayed_max", row=0, column="v")]
    )

    assert explain(draft, result).text == explain(draft, result).text


def test_explanation_always_declares_verification() -> None:
    result = make_result(rows=[{"v": 5.0}], matched=1)
    draft = ExplanationDraft(claims=[CellClaim(kind="cell", row=0, column="v")])

    assert explain(draft, result).verified is True
    assert render_fallback(result).verified is True


# ---------------------------------------------------------------------------
# integration: truncation through the real engine
# ---------------------------------------------------------------------------


def test_single_row_truncated_result_needs_ordering_from_the_engine() -> None:
    frame = pd.DataFrame(
        {"g": ["a", "b", "c"], "v": [1.0, 2.0, 3.0]}
    )
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["g"],
        aggregations=[{"function": "sum", "column": "v"}],
        limit=1,
    )
    result = AnalysisEngine(Settings()).execute("ds", frame, plan)

    assert result.execution.truncated is True
    assert result.result_row_count == 1

    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column="sum_v")]
    )

    accepted = explain(draft, result, effective_ordering(plan))
    rejected = explain(draft, result)

    assert accepted.source == "ai_assisted"
    assert accepted.claims != ()
    assert rejected.source == "deterministic_fallback"


def test_engine_ordering_proves_the_global_maximum() -> None:
    frame = pd.DataFrame(
        {"g": ["a", "b", "c"], "v": [1.0, 9.0, 3.0]}
    )
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["g"],
        aggregations=[{"function": "sum", "column": "v"}],
        limit=1,
    )
    result = AnalysisEngine(Settings()).execute("ds", frame, plan)
    ordering = effective_ordering(plan)

    assert ordering[0].column == "sum_v"
    assert ordering[0].direction == "desc"
    assert result.rows[0]["sum_v"] == 9.0

    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column="sum_v")]
    )
    assert explain(draft, result, ordering).source == "ai_assisted"


def test_engine_caller_sort_override_blocks_a_global_extreme() -> None:
    """The real counter-example: ordering by count says nothing about the sum."""

    frame = pd.DataFrame(
        {"g": ["a", "a", "b"], "v": [1.0, 2.0, 99.0]}
    )
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["g"],
        aggregations=[
            {"function": "count", "column": None},
            {"function": "sum", "column": "v"},
        ],
        sort=[{"column": "count", "direction": "desc"}],
        limit=1,
    )
    result = AnalysisEngine(Settings()).execute("ds", frame, plan)
    ordering = effective_ordering(plan)

    assert ordering[0].column == "count"
    assert result.rows[0]["sum_v"] == 3.0

    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column="sum_v")]
    )

    assert explain(draft, result, ordering).source == "deterministic_fallback"


def test_engine_null_ordering_does_not_affect_the_proof() -> None:
    """A non-null first row is the extreme under either null policy."""

    frame = pd.DataFrame({"g": ["a", "b", "c"], "v": [1.0, None, 5.0]})
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["g"],
        aggregations=[{"function": "sum", "column": "v"}],
        limit=1,
    )
    result = AnalysisEngine(Settings()).execute("ds", frame, plan)

    assert result.rows[0]["sum_v"] == 5.0

    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column="sum_v")]
    )
    assert explain(draft, result, effective_ordering(plan)).source == "ai_assisted"


# ---------------------------------------------------------------------------
# column labels: escaped, never normalised
# ---------------------------------------------------------------------------

_ESCAPED_CATEGORIES = frozenset({"Cc", "Cf", "Zl", "Zp", "Cs"})


def _has_invisible(text: str) -> bool:
    return any(
        unicodedata.category(character) in _ESCAPED_CATEGORIES
        for character in text
    )


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("a\u2028b", '"a\\u{2028}b"'),  # line separator
        ("a\u2029b", '"a\\u{2029}b"'),  # paragraph separator
        ("a\u200bb", '"a\\u{200B}b"'),  # zero-width space
        ("a\u00adb", '"a\\u{00AD}b"'),  # soft hyphen
        ("a\tb", '"a\\u{0009}b"'),
        ("a\nb", '"a\\u{000A}b"'),
        ("a\x00b", '"a\\u{0000}b"'),
        ("a\x7fb", '"a\\u{007F}b"'),
        ("\ud800", '"\\u{D800}"'),  # lone surrogate
        ("\U000e0001", '"\\u{000E0001}"'),  # astral format character
    ],
)
def test_column_labels_escape_unprintable_characters(
    raw: str, expected: str
) -> None:
    assert format_column_label(raw) == expected


def test_escaping_produces_ascii_only() -> None:
    assert format_column_label("a\u200bb").isascii()


def test_a_label_of_only_invisible_characters_is_not_empty() -> None:
    label = format_column_label("\u200b")

    assert label == '"\\u{200B}"'
    assert label != '""'
    assert not _has_invisible(label)


def test_spaces_are_preserved_so_labels_cannot_merge() -> None:
    assert format_column_label("  padded  ") == '"  padded  "'
    assert format_column_label("a  b") != format_column_label("a b")


def test_an_ordinary_space_and_a_zero_width_space_stay_distinct() -> None:
    assert format_column_label("a b") != format_column_label("a\u200bb")


def test_a_literal_escape_sequence_stays_distinct_from_the_character() -> None:
    literal = format_column_label("\\u{200B}")
    escaped = format_column_label("\u200b")

    assert literal == '"\\\\u{200B}"'
    assert literal != escaped


def test_backslash_and_quote_are_both_escaped() -> None:
    assert format_column_label('a\\"b') == '"a\\\\""b"'


def test_two_columns_differing_only_by_an_invisible_character_render_distinctly() -> (
    None
):
    plain, hidden = "a b", "a\u200bb"
    result = make_result(
        operation="max", rows=[{plain: 1.0, hidden: 2.0}], matched=1, source=1
    )
    draft = ExplanationDraft(
        claims=[
            CellClaim(kind="cell", row=0, column=plain),
            CellClaim(kind="cell", row=0, column=hidden),
        ]
    )

    lines = body_lines(explain(draft, result).text)
    labels = [line.split(" in row")[0] for line in lines]

    assert len(lines) == 2
    assert len(set(labels)) == 2
    assert labels[0] == '"a b"'
    assert labels[1] == '"a\\u{200B}b"'


def test_escaping_is_deterministic() -> None:
    raw = "a\u200b\\b"

    assert {format_column_label(raw) for _ in range(50)} == {
        format_column_label(raw)
    }


def test_escaping_never_truncates_a_label() -> None:
    raw = "\u200b" * 256

    label = format_column_label(raw)

    assert len(label) == 2 + 256 * len("\\u{200B}")
    assert label.endswith('"')


def test_an_oversized_escaped_label_is_rejected_not_truncated() -> None:
    column = "\u200b" * 256
    result = make_result(operation="max", rows=[{column: 1.0}], matched=1, source=1)
    draft = ExplanationDraft(claims=[CellClaim(kind="cell", row=0, column=column)])

    outcome = validate_claims(draft, result)

    assert outcome.accepted == ()
    assert [r.reason for r in outcome.rejections] == [
        RejectionReason.STATEMENT_TOO_LONG
    ]

    rendered = explain(draft, result)

    assert rendered.source == "deterministic_fallback"
    assert rendered.claims == []
    assert "\\u{200B}" not in rendered.text


def test_a_modestly_escaped_label_still_fits_the_statement_budget() -> None:
    column = "c" * 255 + "\u2028"
    result = make_result(operation="max", rows=[{column: 1.0}], matched=1, source=1)
    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column=column)]
    )

    statement = body_lines(explain(draft, result).text)[0]

    assert statement_within_cap(statement)


def test_explanation_text_carries_no_invisible_character_from_a_label() -> None:
    column = "a\u2028b"
    result = make_result(
        operation="count_rows", rows=[{column: 5}], matched=1, source=1
    )
    draft = ExplanationDraft(claims=[CellClaim(kind="cell", row=0, column=column)])

    text = explain(draft, result).text

    assert "\u2028" not in text
    assert "\\u{2028}" in text
    assert len(body_lines(text)) == 1


def test_the_statement_and_text_limits_are_unchanged() -> None:
    assert MAX_STATEMENT_CHARS == 440
    assert MAX_EXPLANATION_TEXT_CHARS == 4000


# ---------------------------------------------------------------------------
# surrogates never reach the rendered text
# ---------------------------------------------------------------------------


def test_a_surrogate_value_renders_without_raising() -> None:
    result = make_result(operation="max", rows=[{"v": "\ud800"}], matched=1, source=1)
    draft = ExplanationDraft(claims=[CellClaim(kind="cell", row=0, column="v")])

    rendered = explain(draft, result)

    assert rendered.source == "ai_assisted"
    assert "\ud800" not in rendered.text


def test_a_surrogate_filter_column_renders_without_raising() -> None:
    result = make_result(
        operation="max",
        rows=[{"v": 1.0}],
        matched=1,
        source=1,
        filters=(("\ud800", "gt"),),
    )
    draft = ExplanationDraft(claims=[FilterClaim(kind="filter", index=0)])

    rendered = explain(draft, result)

    assert rendered.source == "ai_assisted"
    assert "\\u{D800}" in rendered.text
    assert "\ud800" not in rendered.text


def test_the_claim_schema_refuses_a_surrogate_column_name() -> None:
    """The model cannot express one; the escape is defence in depth."""

    with pytest.raises(ValidationError):
        CellClaim(kind="cell", row=0, column="\ud800")


# ---------------------------------------------------------------------------
# public surface: the unsafe render wrapper is gone
# ---------------------------------------------------------------------------


def test_the_unsafe_render_wrapper_is_not_exported() -> None:
    """It trusted any validation; removing it is the safety mechanism."""

    assert not hasattr(explanation, "render_explanation")
    assert "render_explanation" not in explanation.__all__


# ---------------------------------------------------------------------------
# unrenderable extreme values never raise
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("truncated", [False, True])
def test_explain_never_raises_for_an_unrenderable_extreme_claim(
    truncated: bool,
) -> None:
    result = make_result(
        operation="top_n" if truncated else "max",
        rows=[{"v": [1, 2]}],
        matched=3,
        source=3,
        truncated=truncated,
        group_by=("g",) if truncated else (),
    )
    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column="v")]
    )
    ordering = (OrderTerm(column="v", direction="desc"),)

    rendered = explain(draft, result, ordering)

    assert rendered.source == "deterministic_fallback"
    assert rendered.claims == []


# ---------------------------------------------------------------------------
# singular counts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filters, field, expected",
    [
        ((), "source_row_count", "The stored dataset contains 1 row."),
        ((), "matched_row_count", "The only stored row was included."),
        (
            (("v", "gt"),),
            "matched_row_count",
            "The only stored row matched the filters.",
        ),
        (
            (("v", "gt"),),
            "source_row_count",
            "The stored dataset contains 1 row.",
        ),
    ],
)
def test_single_row_counts_are_grammatical(
    filters: tuple[tuple[str, str], ...], field: str, expected: str
) -> None:
    result = make_result(rows=[{"v": 1.0}], matched=1, source=1, filters=filters)

    assert body_lines(render_count(result, field)) == [expected]


def test_no_match_names_a_single_stored_row() -> None:
    result = make_result(rows=[], matched=0, source=1, filters=(("v", "gt"),))

    assert body_lines(render_count(result, "matched_row_count")) == [
        "No stored rows matched the filters; the dataset contains 1 row."
    ]


@pytest.mark.parametrize(
    "operation, rows, truncated, expected",
    [
        (
            "count_rows",
            [{"row_count": 1}],
            False,
            "The analysis was computed over the single stored row.",
        ),
        (
            "group_by",
            [{"g": "a"}],
            False,
            "The single stored row was grouped into a single group.",
        ),
        (
            "top_n",
            [{"g": "a"}],
            True,
            "The single stored row was grouped; the first group is shown and "
            "the total is not known.",
        ),
        (
            "missing_values",
            [{"column": "a"}],
            False,
            "Null counts were produced for a single column over the single "
            "stored row.",
        ),
    ],
)
def test_fallback_uses_singular_wording_for_one_row(
    operation: str,
    rows: list[dict[str, object]],
    truncated: bool,
    expected: str,
) -> None:
    result = make_result(
        operation=operation,
        rows=rows,
        matched=1,
        source=1,
        truncated=truncated,
        group_by=("g",) if operation in {"group_by", "top_n"} else (),
    )

    assert body_lines(render_fallback(result).text) == [expected]


def test_fallback_names_a_single_stored_row_when_nothing_matched() -> None:
    result = make_result(rows=[], matched=0, source=1)

    assert render_fallback(result).text == (
        f"{HEADER}\nNo rows matched the analysis. The stored dataset contains "
        "1 row."
    )


# ---------------------------------------------------------------------------
# truncation notice unit follows the result rows
# ---------------------------------------------------------------------------


def test_missing_values_truncation_notice_uses_column_wording() -> None:
    result = make_result(
        operation="missing_values",
        rows=[{"column": "a"}],
        matched=6,
        source=6,
        truncated=True,
    )
    draft = ExplanationDraft(
        claims=[CountClaim(kind="count", field="result_row_count")]
    )

    lines = body_lines(explain(draft, result).text)

    assert lines[0].startswith("Null counts were produced for the first column")
    assert lines[1] == (
        "The result was limited to a single column; only that column is shown."
    )


def test_missing_values_plural_truncation_notice_uses_column_wording() -> None:
    result = make_result(
        operation="missing_values",
        rows=[{"column": "a"}, {"column": "b"}],
        matched=6,
        source=6,
        truncated=True,
    )
    draft = ExplanationDraft(
        claims=[CountClaim(kind="count", field="result_row_count")]
    )

    assert body_lines(explain(draft, result).text)[1] == (
        "The result was limited to 2 columns; only the first 2 are shown."
    )


# ---------------------------------------------------------------------------
# pipeline input provenance
# ---------------------------------------------------------------------------


def _pipeline_result(
    *,
    input_source: str,
    dataset_row_count: int | None,
    source: int,
    matched: int,
    rows: list[dict[str, object]],
    operation: str = "percentile",
    filters: tuple[tuple[str, str], ...] = (),
    group_by: tuple[str, ...] = (),
) -> AnalysisResult:
    return AnalysisResult(
        dataset_id="ds",
        operation=operation,
        columns_used=[],
        group_by=list(group_by),
        date_grouping=None,
        filters_applied=[
            AppliedFilter(column=column, operator=operator)
            for column, operator in filters
        ],
        source_row_count=source,
        matched_row_count=matched,
        result_row_count=len(rows),
        rows=rows,
        execution=ExecutionMetadata(
            duration_ms=1.0,
            sql="SELECT 1",
            parameter_count=0,
            row_limit=100,
            truncated=False,
        ),
        evidence=[],
        limitations=[],
        input_source=input_source,
        dataset_row_count=dataset_row_count,
    )


def test_pipeline_count_claims_label_the_intermediate_input() -> None:
    result = _pipeline_result(
        input_source="grouped",
        dataset_row_count=4,
        source=2,
        matched=2,
        rows=[{"percentile_sum_amount": 50.0}],
    )

    assert body_lines(render_count(result, "source_row_count")) == [
        "The input from step 'grouped' contains 2 rows."
    ]
    assert body_lines(render_count(result, "matched_row_count")) == [
        "All 2 rows from step 'grouped' were included."
    ]


def test_pipeline_count_claims_never_call_an_intermediate_count_stored() -> None:
    result = _pipeline_result(
        input_source="grouped",
        dataset_row_count=4,
        source=2,
        matched=1,
        rows=[{"v": 1.0}],
        filters=(("v", "gt"),),
    )

    source_line = body_lines(render_count(result, "source_row_count"))[0]
    matched_line = body_lines(render_count(result, "matched_row_count"))[0]
    assert "stored" not in source_line
    assert "stored" not in matched_line
    assert source_line == "The input from step 'grouped' contains 2 rows."
    assert matched_line == "1 of 2 rows from step 'grouped' matched the filters."


def test_pipeline_fallback_explains_the_intermediate_input_and_dataset_size() -> None:
    result = _pipeline_result(
        input_source="grouped",
        dataset_row_count=4,
        source=2,
        matched=2,
        rows=[{"percentile_sum_amount": 50.0}],
    )

    text = render_fallback(result).text

    assert text == (
        f"{HEADER}\n"
        "The analysis was computed over all 2 input rows from step 'grouped'. "
        "The stored dataset contains 4 rows."
    )
    assert "stored rows" not in text


def test_pipeline_fallback_with_zero_matched_rows_names_the_step() -> None:
    result = _pipeline_result(
        input_source="grouped",
        dataset_row_count=4,
        source=2,
        matched=0,
        rows=[{"v": None}],
        filters=(("v", "gt"),),
    )

    text = render_fallback(result).text

    assert "The input from step 'grouped' contains 2 rows." in text
    assert "The stored dataset contains 4 rows." in text
    assert "No rows matched the analysis." in text


def test_single_step_results_keep_stored_dataset_wording() -> None:
    result = make_result(
        operation="percentile", rows=[{"v": 1.0}], matched=4, source=6
    )

    assert result.input_source == "dataset"
    assert result.dataset_row_count is None
    assert render_count(result, "source_row_count") == (
        f"{HEADER}\nThe stored dataset contains 6 rows."
    )
    assert body_lines(render_fallback(result).text) == [
        "The analysis was computed over 4 of 6 stored rows."
    ]
