"""Claim validation and deterministic explanation rendering.

The model never supplies a number or a sentence. It supplies an
:class:`~datapilot.schemas.explanation.ExplanationDraft` whose claims are
*coordinates* into an :class:`~datapilot.analysis.results.AnalysisResult` that
the application has already computed. This module decides, locally and without
any provider call, which coordinates are sound, and then writes the sentence
itself from the stored value.

Two properties are load-bearing:

* **Nothing unverified is ever rendered.** A claim is rendered only after the
  value it points at has been read from the result and checked against the
  claim's semantics. There is no path that renders model text.
* **Ordering is data, not prose.** The ranking term arrives as
  :class:`~datapilot.analysis.compiler.OrderTerm` values produced by the same
  function that builds the SQL ``ORDER BY``, so a truncated global extreme can
  be judged without parsing SQL or evidence strings.

A third property is available to callers that supply a bounded payload: the
coordinates the payload exposed become a *gate*. A claim may not cite a row or
column the model was never shown, even when the original result contains it.
The gate only narrows which coordinates are citable; every value is still read
from, and validated against, the original result.

Global extremes rest on one observation. Under an ordering whose first term is
the claimed column, a non-null first row is the extreme of the complete result
*whichever way nulls are placed*: if nulls sorted first, a null would occupy
that row, so a non-null row proves there are none, and the order is total on the
remaining values. Correctness therefore does not depend on a database default.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Final, Sequence

from datapilot.ai.formatting import (
    format_column_label,
    format_value,
    is_renderable_scalar,
    statement_within_cap,
)
from datapilot.analysis.compiler import OrderTerm
from datapilot.analysis.plan import date_grouping_alias
from datapilot.analysis.results import AnalysisResult
from datapilot.schemas.explanation import (
    MAX_EXPLANATION_TEXT_CHARS,
    CellClaim,
    Claim,
    CountClaim,
    ExplanationDraft,
    ExtremeClaim,
    FilterClaim,
    RenderedExplanation,
)

#: Fixed first line of every explanation. Neutral: it describes the artefact,
#: never an author.
HEADER: Final[str] = "Analysis result:"

_GROUPED_OPERATIONS: Final[frozenset[str]] = frozenset({"group_by", "top_n"})

#: Value-free phrasing for every filter operator the plan schema can produce.
#: An operator outside this map is rejected rather than interpolated, because
#: ``AppliedFilter.operator`` is a plain string at the result boundary.
_OPERATOR_LABELS: Final[dict[str, str]] = {
    "eq": "equals",
    "ne": "does not equal",
    "gt": "is greater than",
    "gte": "is greater than or equal to",
    "lt": "is less than",
    "lte": "is less than or equal to",
    "is_null": "is missing",
    "is_not_null": "is present",
    "in": "is one of a fixed list",
    "not_in": "is not one of a fixed list",
    "contains": "contains",
    "starts_with": "starts with",
    "between": "is within a range",
}

#: Statement suffixes for each extreme kind. The first ordering term decides
#: whether the assertion is supportable; the suffix only states the result.
_EXTREME_SUFFIXES: Final[dict[str, str]] = {
    "displayed_max": " is the largest displayed value: ",
    "displayed_min": " is the smallest displayed value: ",
    "global_max": " is the largest value overall: ",
    "global_min": " is the smallest value overall: ",
}


class RejectionReason(StrEnum):
    """Stable, content-free codes explaining why one claim was rejected.

    Safe to log: a code carries no cell value, no column name, and no filter
    value, so recording it cannot widen the blast radius of a response.
    """

    ROW_OUT_OF_BOUNDS = "row_out_of_bounds"
    COLUMN_NOT_FOUND = "column_not_found"
    ROW_NOT_IN_PAYLOAD = "row_not_in_payload"
    COLUMN_NOT_IN_PAYLOAD = "column_not_in_payload"
    UNSUPPORTED_VALUE_TYPE = "unsupported_value_type"
    NULL_NOT_AN_EXTREME = "null_not_an_extreme"
    NO_COMPARABLE_VALUES = "no_comparable_values"
    INCOMPARABLE_VALUES = "incomparable_values"
    NOT_AN_EXTREME = "not_an_extreme"
    GLOBAL_REQUIRES_LEADING_ORDER = "global_requires_leading_order"
    GLOBAL_DIRECTION_MISMATCH = "global_direction_mismatch"
    GLOBAL_ON_GROUP_KEY = "global_on_group_key"
    GLOBAL_REQUIRES_COMPLETE_PAYLOAD = "global_requires_complete_payload"
    FILTER_INDEX_OUT_OF_BOUNDS = "filter_index_out_of_bounds"
    UNSUPPORTED_OPERATOR = "unsupported_operator"
    STATEMENT_TOO_LONG = "statement_too_long"


@dataclass(frozen=True, slots=True)
class Rejection:
    """One rejected claim, identified by position rather than by content."""

    position: int
    kind: str
    reason: RejectionReason


@dataclass(frozen=True, slots=True)
class ClaimValidation:
    """The outcome of validating one draft against one result.

    ``len(accepted) + len(rejections)`` always equals the draft's claim count,
    so a caller can account for every claim the model proposed.
    """

    accepted: tuple[Claim, ...]
    rejections: tuple[Rejection, ...]
    result_truncated: bool

    @property
    def has_accepted(self) -> bool:
        return bool(self.accepted)

    @property
    def all_rejected(self) -> bool:
        return not self.accepted


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def _is_numeric(value: object) -> bool:
    """True for a real number. ``bool`` is excluded despite subclassing int."""

    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _group_keys(result: AnalysisResult) -> frozenset[str]:
    """The result columns that are grouping keys rather than measurements."""

    keys = set(result.group_by)
    if result.date_grouping is not None:
        keys.add(date_grouping_alias(result.date_grouping))
    return frozenset(keys)


def _exposed_columns(
    payload: Mapping[str, Any] | None,
) -> dict[int, frozenset[str]] | None:
    """The coordinates an explanation payload actually exposed, or ``None``.

    ``None`` means no payload was supplied and no exposure gate applies. A
    malformed payload exposes nothing, so every cell and extreme claim is
    rejected: the gate fails closed rather than trusting a broken projection.
    """

    if payload is None:
        return None

    exposed: dict[int, frozenset[str]] = {}
    if payload.get("aggregates_shared") is False:
        return exposed
    rows = payload.get("rows")
    columns = payload.get("columns")
    if not isinstance(rows, list):
        return exposed
    if columns is not None and (
        not isinstance(columns, list)
        or not all(isinstance(column, str) for column in columns)
    ):
        return exposed
    for entry in rows:
        if not isinstance(entry, Mapping):
            return {}
        index = entry.get("row")
        values = entry.get("values")
        if (
            not isinstance(index, int)
            or isinstance(index, bool)
            or index < 0
            or index in exposed
            or not isinstance(values, Mapping)
            or not all(isinstance(column, str) for column in values)
        ):
            return {}
        visible = frozenset(values)
        exposed[index] = (
            visible if columns is None else visible.intersection(columns)
        )
    return exposed


def _exposure_rejection(
    row: int,
    column: str,
    exposed: dict[int, frozenset[str]],
) -> RejectionReason | None:
    """Reject a coordinate the payload never exposed, even if the result has it."""

    columns = exposed.get(row)
    if columns is None:
        return RejectionReason.ROW_NOT_IN_PAYLOAD
    if column not in columns:
        return RejectionReason.COLUMN_NOT_IN_PAYLOAD
    return None


def _compare_extreme(
    value: object,
    rows: Sequence[dict[str, object]],
    column: str,
    is_max: bool,
) -> RejectionReason | None:
    """Check ``value`` against every non-null candidate in ``rows``.

    Comparison is restricted to numbers. The displayed path compares in Python
    while the global path is decided by the database, and for text the two need
    not agree; restricting to numbers makes the two paths provably consistent.
    """

    comparable = [row.get(column) for row in rows]
    present = [item for item in comparable if item is not None]
    if not present:  # pragma: no cover - the claimed value is itself a candidate
        return RejectionReason.NO_COMPARABLE_VALUES
    if not all(_is_numeric(item) for item in present):
        return RejectionReason.INCOMPARABLE_VALUES
    if not _is_numeric(value):
        return RejectionReason.INCOMPARABLE_VALUES
    target = max(present) if is_max else min(present)  # type: ignore[type-var]
    return None if value == target else RejectionReason.NOT_AN_EXTREME


def _cell_rejection(
    claim: CellClaim,
    result: AnalysisResult,
    exposed: dict[int, frozenset[str]] | None,
) -> RejectionReason | None:
    rows = result.rows
    if claim.row >= len(rows):
        return RejectionReason.ROW_OUT_OF_BOUNDS
    row = rows[claim.row]
    if claim.column not in row:
        return RejectionReason.COLUMN_NOT_FOUND
    if exposed is not None:
        unexposed = _exposure_rejection(claim.row, claim.column, exposed)
        if unexposed is not None:
            return unexposed
    if not is_renderable_scalar(row[claim.column]):
        return RejectionReason.UNSUPPORTED_VALUE_TYPE
    return None


def _extreme_rejection(
    claim: ExtremeClaim,
    result: AnalysisResult,
    ordering: Sequence[OrderTerm],
    exposed: dict[int, frozenset[str]] | None,
) -> RejectionReason | None:
    rows = result.rows
    if claim.row >= len(rows):
        return RejectionReason.ROW_OUT_OF_BOUNDS
    if claim.column not in rows[claim.row]:
        return RejectionReason.COLUMN_NOT_FOUND
    if exposed is not None:
        # A claim cannot rest on a row or column the model was never shown,
        # even when the original result contains that coordinate.
        unexposed = _exposure_rejection(claim.row, claim.column, exposed)
        if unexposed is not None:
            return unexposed

    is_max = claim.kind.endswith("max")
    is_global = claim.kind.startswith("global")
    value = rows[claim.row][claim.column]

    if is_global and claim.column in _group_keys(result):
        # "The largest region name" is not a business answer, and text ordering
        # depends on collation the result does not pin down.
        return RejectionReason.GLOBAL_ON_GROUP_KEY

    if is_global and exposed is not None and any(
        claim.column not in exposed.get(index, frozenset())
        for index in range(len(rows))
    ):
        # Ordering still proves engine-truncated extremes when the payload is
        # complete. A model seeing only a subset of the returned result may not
        # assert a global extreme, even if its chosen coordinate is visible.
        return RejectionReason.GLOBAL_REQUIRES_COMPLETE_PAYLOAD

    if is_global and result.execution.truncated:
        # Every ordering rule applies even when only one row came back: a
        # single returned row is not by itself evidence of a global extreme.
        if claim.row != 0:
            return RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
        if not ordering:
            return RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
        head = ordering[0]
        if head.column != claim.column:
            return RejectionReason.GLOBAL_REQUIRES_LEADING_ORDER
        expected = "desc" if is_max else "asc"
        if head.direction != expected:
            return RejectionReason.GLOBAL_DIRECTION_MISMATCH
        if value is None:
            return RejectionReason.NULL_NOT_AN_EXTREME
        if not is_renderable_scalar(value):
            # Rendering reads this value, so an unrenderable one can never be
            # shown. Checked before the single-row shortcut, which would
            # otherwise accept it on the strength of the ordering alone.
            return RejectionReason.UNSUPPORTED_VALUE_TYPE
        if len(rows) == 1:
            # The ordering alone establishes the extreme; no comparison is
            # performed, so any renderable scalar type is admissible here.
            return None
        return _compare_extreme(value, rows, claim.column, is_max)

    # A complete result: displayed and global ranges coincide.
    if value is None:
        return RejectionReason.NULL_NOT_AN_EXTREME
    if not is_renderable_scalar(value):
        return RejectionReason.UNSUPPORTED_VALUE_TYPE
    if len(rows) == 1:
        return None
    return _compare_extreme(value, rows, claim.column, is_max)


def _filter_rejection(
    claim: FilterClaim, result: AnalysisResult
) -> RejectionReason | None:
    applied = result.filters_applied
    if claim.index >= len(applied):
        return RejectionReason.FILTER_INDEX_OUT_OF_BOUNDS
    if applied[claim.index].operator not in _OPERATOR_LABELS:
        return RejectionReason.UNSUPPORTED_OPERATOR
    return None


def _rejection_for(
    claim: Claim,
    result: AnalysisResult,
    ordering: Sequence[OrderTerm],
    exposed: dict[int, frozenset[str]] | None,
) -> RejectionReason | None:
    if isinstance(claim, CellClaim):
        return _cell_rejection(claim, result, exposed)
    if isinstance(claim, ExtremeClaim):
        return _extreme_rejection(claim, result, ordering, exposed)
    if isinstance(claim, CountClaim):
        # Every count field exists on the result and the field name is a closed
        # literal, so a count claim can never fail validation.
        return None
    if isinstance(claim, FilterClaim):
        return _filter_rejection(claim, result)
    # Unreachable: Claim is a closed discriminated union.
    return RejectionReason.UNSUPPORTED_VALUE_TYPE


def validate_claims(
    draft: ExplanationDraft,
    result: AnalysisResult,
    ordering: Sequence[OrderTerm] = (),
    *,
    payload: Mapping[str, Any] | None = None,
) -> ClaimValidation:
    """Validate every claim in ``draft`` against ``result``.

    Pure and local: no provider call, no dataset access, no logging of claim
    content. ``ordering`` must come from
    :func:`datapilot.analysis.compiler.effective_ordering` for the plan that
    produced ``result``; it is consulted only for truncated global extremes.

    ``payload`` is optional and, when given, turns the explanation payload into
    an enforcement boundary: a claim may only reference a row and column the
    payload actually exposed. Values are still read from ``result``, so the
    payload restricts *which* coordinates are citable, never *what they mean*.
    Omitting it keeps the coordinate-agnostic behaviour unchanged.

    An accepted claim is one that is *sound and renderable*: its sentence is
    composed here to check the per-statement budget, so a claim whose sentence
    would be too long is rejected with :attr:`RejectionReason.STATEMENT_TOO_LONG`
    rather than dropped later without a record. Composing the sentence here is
    what makes the rejection carry a position.
    """

    exposed = _exposed_columns(payload)
    accepted: list[Claim] = []
    rejections: list[Rejection] = []
    for position, claim in enumerate(draft.claims):
        reason = _rejection_for(claim, result, ordering, exposed)
        if reason is None and not statement_within_cap(_statement_for(claim, result)):
            reason = RejectionReason.STATEMENT_TOO_LONG
        if reason is None:
            accepted.append(claim)
        else:
            rejections.append(
                Rejection(position=position, kind=claim.kind, reason=reason)
            )
    return ClaimValidation(
        accepted=tuple(accepted),
        rejections=tuple(rejections),
        result_truncated=result.execution.truncated,
    )


# ---------------------------------------------------------------------------
# Statement rendering
# ---------------------------------------------------------------------------


def _result_row_count_statement(result: AnalysisResult) -> str:
    """Describe the returned rows without ever implying a total.

    ``result_row_count`` counts returned output rows: groups for a grouped
    analysis, reported columns for ``missing_values``, and the single output row
    of an aggregate. Under truncation the total is unknowable from the result,
    so the sentence says so instead of staying silent.
    """

    shown = result.result_row_count
    matched = result.matched_row_count
    truncated = result.execution.truncated

    if result.operation in _GROUPED_OPERATIONS:
        if matched == 0:
            return "The analysis produced no groups because no rows matched."
        if truncated:
            if shown == 1:
                return (
                    "The analysis returned the first group; the total number "
                    "of groups is not known."
                )
            return (
                f"The analysis returned the first {shown} groups; the total "
                f"number of groups is not known."
            )
        if shown == 1:
            return "The analysis grouped the matching rows into a single group."
        return f"The analysis grouped the matching rows into {shown} groups."

    if result.operation == "missing_values":
        if matched == 0:
            if shown == 1:
                return (
                    "Null counts were reported for a single column, but no "
                    "rows matched the analysis."
                )
            return (
                f"Null counts were reported for {shown} columns, but no rows "
                f"matched the analysis."
            )
        if truncated:
            if shown == 1:
                return (
                    "Null counts were produced for the first column; the total "
                    "number of columns is not known."
                )
            return (
                f"Null counts were produced for the first {shown} columns; the "
                f"total number of columns is not known."
            )
        if shown == 1:
            return "Null counts were produced for a single column."
        return f"Null counts were produced for {shown} columns."

    # count_rows and the scalar aggregates always return exactly one row.
    if matched == 0:
        return "The analysis returned a single result row, but no rows matched."
    if shown == 1:
        return "The analysis returned a single result row."
    return f"The analysis returned {shown} result rows."


def _row_count(count: int) -> str:
    """``"1 row"`` / ``"6 rows"`` — the count and its unit, never "1 rows"."""

    return "1 row" if count == 1 else f"{count} rows"


def _count_statement(field: str, result: AnalysisResult) -> str:
    source = result.source_row_count
    matched = result.matched_row_count
    input_source = result.input_source

    if field == "source_row_count":
        if input_source != "dataset":
            return (
                f"The input from step '{input_source}' contains "
                f"{_row_count(source)}."
            )
        return f"The stored dataset contains {_row_count(source)}."

    if field == "matched_row_count":
        if input_source != "dataset":
            if not result.filters_applied:
                if source == 1:
                    return (
                        f"The only row from step '{input_source}' was included."
                    )
                return (
                    f"All {source} rows from step '{input_source}' were "
                    "included."
                )
            if matched == 0:
                return (
                    f"No rows from step '{input_source}' matched the filters; "
                    f"that input contains {_row_count(source)}."
                )
            if matched == source:
                if source == 1:
                    return (
                        f"The only row from step '{input_source}' matched the "
                        "filters."
                    )
                return (
                    f"All {source} rows from step '{input_source}' matched the "
                    "filters."
                )
            return (
                f"{matched} of {source} rows from step '{input_source}' "
                "matched the filters."
            )
        if not result.filters_applied:
            if source == 1:
                return "The only stored row was included."
            return f"All {source} stored rows were included."
        if matched == 0:
            return (
                f"No stored rows matched the filters; the dataset contains "
                f"{_row_count(source)}."
            )
        if matched == source:
            if source == 1:
                return "The only stored row matched the filters."
            return f"All {source} stored rows matched the filters."
        return f"{matched} of {source} stored rows matched the filters."

    return _result_row_count_statement(result)


def _statement_for(claim: Claim, result: AnalysisResult) -> str:
    """Render exactly one validated claim as one sentence."""

    if isinstance(claim, CellClaim):
        value = format_value(result.rows[claim.row][claim.column])
        return (
            f"{format_column_label(claim.column)} in row {claim.row} is {value}."
        )
    if isinstance(claim, ExtremeClaim):
        value = format_value(result.rows[claim.row][claim.column])
        suffix = _EXTREME_SUFFIXES[claim.kind]
        return f"{format_column_label(claim.column)}{suffix}{value}."
    if isinstance(claim, CountClaim):
        return _count_statement(claim.field, result)
    if isinstance(claim, FilterClaim):
        applied = result.filters_applied[claim.index]
        label = _OPERATOR_LABELS[applied.operator]
        return (
            f"A filter was applied to {format_column_label(applied.column)} "
            f"using {label}."
        )
    # Unreachable: only the four claim types above exist.
    raise TypeError("unsupported claim type")


def _truncation_notice(result: AnalysisResult) -> str:
    """State the limit in the unit the returned rows actually are.

    ``missing_values`` returns one row per reported column, so calling those
    rows "rows" would contradict the statement rendered next to the notice.
    """

    limit = result.execution.row_limit
    shown = result.result_row_count
    unit = "column" if result.operation == "missing_values" else "row"
    if shown == 1:
        return (
            f"The result was limited to a single {unit}; only that {unit} "
            f"is shown."
        )
    return (
        f"The result was limited to {limit} {unit}s; only the first {shown} "
        f"are shown."
    )


def _assemble(
    statements: Sequence[str],
    notice: str,
    *,
    max_chars: int = MAX_EXPLANATION_TEXT_CHARS,
) -> tuple[str, int]:
    """Join whole statements under a character budget.

    A statement is included intact or not at all: nothing is ever cut mid-way,
    because a partial sentence could assert something the claim does not
    support. The returned count tells the caller how many claims the text
    actually represents, which is what keeps ``claims`` and ``text`` in step.

    ``max_chars`` is exposed so tests can force the defensive drop path; at the
    default it is unreachable, because eight worst-case statements plus the
    header and notice total 3392 characters.
    """

    header_cost = len(HEADER) + 1
    notice_text = notice
    notice_cost = (len(notice_text) + 1) if notice_text else 0
    if header_cost + notice_cost > max_chars:  # pragma: no cover - defensive
        notice_text, notice_cost = "", 0

    budget = max_chars - header_cost - notice_cost
    kept: list[str] = []
    used = 0
    for statement in statements:
        cost = len(statement) + 1
        if used + cost > budget:
            break
        kept.append(statement)
        used += cost

    parts = [HEADER, *kept]
    if notice_text:
        parts.append(notice_text)
    return "\n".join(parts), len(kept)


# ---------------------------------------------------------------------------
# Fallback
# ---------------------------------------------------------------------------


def _fallback_text(result: AnalysisResult) -> str:
    """Describe the result using verified counts only.

    No values, no group labels, no limitations, and no suggestion that a model
    wrote anything. Empty detection keys on ``matched_row_count``, because
    ``result_row_count`` is non-zero for aggregates and ``missing_values`` even
    when nothing matched. A pipeline projection labels its intermediate input
    explicitly so an intermediate row count is never described as the stored
    dataset size.
    """

    source = result.source_row_count
    matched = result.matched_row_count
    shown = result.result_row_count
    truncated = result.execution.truncated

    if result.input_source != "dataset":
        step = f"step '{result.input_source}'"
        dataset_note = (
            f" The stored dataset contains "
            f"{_row_count(result.dataset_row_count)}."
            if result.dataset_row_count is not None
            else ""
        )
        if matched == 0:
            return (
                f"No rows matched the analysis. The input from {step} contains "
                f"{_row_count(source)}.{dataset_note}"
            )

        single = matched == source == 1
        scope_mid = (
            f"the single input row from {step}"
            if single
            else (
                f"all {source} input rows from {step}"
                if matched == source
                else f"{matched} of {source} input rows from {step}"
            )
        )
        if single:
            scope_sentence, scope_verb = (
                f"The single input row from {step}",
                "was",
            )
        elif matched == source:
            scope_sentence, scope_verb = (
                f"All {source} input rows from {step}",
                "were",
            )
        else:
            scope_sentence, scope_verb = (
                f"{matched} of {source} input rows from {step}",
                "were",
            )

        if result.operation == "missing_values":
            if truncated:
                if shown == 1:
                    return (
                        f"Null counts were produced for the first column over "
                        f"{scope_mid}; the total number of columns is not "
                        f"known.{dataset_note}"
                    )
                return (
                    f"Null counts were produced for the first {shown} columns "
                    f"over {scope_mid}; the total number of columns is not "
                    f"known.{dataset_note}"
                )
            if shown == 1:
                return (
                    f"Null counts were produced for a single column over "
                    f"{scope_mid}.{dataset_note}"
                )
            return (
                f"Null counts were produced for {shown} columns over "
                f"{scope_mid}.{dataset_note}"
            )

        if result.operation in _GROUPED_OPERATIONS:
            if truncated:
                if shown == 1:
                    return (
                        f"{scope_sentence} {scope_verb} grouped; the first "
                        f"group is shown and the total is not known."
                        f"{dataset_note}"
                    )
                return (
                    f"{scope_sentence} {scope_verb} grouped; the first {shown} "
                    f"groups are shown and the total is not known."
                    f"{dataset_note}"
                )
            if shown == 1:
                return (
                    f"{scope_sentence} {scope_verb} grouped into a single "
                    f"group.{dataset_note}"
                )
            return (
                f"{scope_sentence} {scope_verb} grouped into {shown} groups."
                f"{dataset_note}"
            )

        return f"The analysis was computed over {scope_mid}.{dataset_note}"

    if matched == 0:
        return (
            f"No rows matched the analysis. The stored dataset contains "
            f"{_row_count(source)}."
        )

    single = matched == source == 1
    scope_mid = (
        "the single stored row"
        if single
        else (
            f"all {source} stored rows"
            if matched == source
            else f"{matched} of {source} stored rows"
        )
    )
    # The grouped sentences take the scope as a subject, so the verb has to
    # agree with it.
    if single:
        scope_sentence, scope_verb = "The single stored row", "was"
    elif matched == source:
        scope_sentence, scope_verb = f"All {source} stored rows", "were"
    else:
        scope_sentence, scope_verb = f"{matched} of {source} stored rows", "were"

    if result.operation == "missing_values":
        if truncated:
            if shown == 1:
                return (
                    f"Null counts were produced for the first column over "
                    f"{scope_mid}; the total number of columns is not known."
                )
            return (
                f"Null counts were produced for the first {shown} columns over "
                f"{scope_mid}; the total number of columns is not known."
            )
        if shown == 1:
            return f"Null counts were produced for a single column over {scope_mid}."
        return f"Null counts were produced for {shown} columns over {scope_mid}."

    if result.operation in _GROUPED_OPERATIONS:
        if truncated:
            if shown == 1:
                return (
                    f"{scope_sentence} {scope_verb} grouped; the first group "
                    f"is shown and the total is not known."
                )
            return (
                f"{scope_sentence} {scope_verb} grouped; the first {shown} "
                f"groups are shown and the total is not known."
            )
        if shown == 1:
            return f"{scope_sentence} {scope_verb} grouped into a single group."
        return f"{scope_sentence} {scope_verb} grouped into {shown} groups."

    return f"The analysis was computed over {scope_mid}."


def render_fallback(result: AnalysisResult) -> RenderedExplanation:
    """Build the deterministic explanation used when no claim survives.

    The header is shared with AI-assisted explanations: it names the artefact,
    not an author, so a fallback never looks like a different kind of answer.
    """

    return RenderedExplanation(
        text=f"{HEADER}\n{_fallback_text(result)}",
        source="deterministic_fallback",
        verified=True,
        claims=[],
    )


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def _render(
    validation: ClaimValidation,
    result: AnalysisResult,
    *,
    max_chars: int = MAX_EXPLANATION_TEXT_CHARS,
) -> RenderedExplanation:
    """Render validated claims, keeping text and ``claims`` exactly in step.

    Every accepted claim already fits the per-statement budget, because
    :func:`validate_claims` checks it, so the only trimming left here is the
    whole-statement drop :func:`_assemble` performs under ``max_chars``.

    This is private on purpose. It trusts its ``validation`` to have been built
    from this same ``result``; :func:`explain` is the entry point that
    guarantees that pairing.
    """

    statements = [_statement_for(claim, result) for claim in validation.accepted]
    notice = _truncation_notice(result) if result.execution.truncated else ""
    text, kept = _assemble(statements, notice, max_chars=max_chars)
    if kept == 0:
        return render_fallback(result)

    return RenderedExplanation(
        text=text,
        source="ai_assisted",
        verified=True,
        claims=list(validation.accepted[:kept]),
    )


def explain(
    draft: ExplanationDraft,
    result: AnalysisResult,
    ordering: Sequence[OrderTerm] = (),
    *,
    payload: Mapping[str, Any] | None = None,
) -> RenderedExplanation:
    """Validate then render one draft, falling back if no claim survives."""

    validation = validate_claims(draft, result, ordering, payload=payload)
    if not validation.has_accepted:
        return render_fallback(result)
    return _render(validation, result)


__all__ = [
    "HEADER",
    "ClaimValidation",
    "Rejection",
    "RejectionReason",
    "explain",
    "render_fallback",
    "validate_claims",
]
