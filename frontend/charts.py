"""Result-shape helpers and chart eligibility for computed analysis results.

The backend computes every value; this module only decides whether a result
*shape* can be drawn without misleading the reader, and which of the returned
rows the chart will show. It never aggregates, ranks, sorts, fills, or
interpolates a value, and it never invents a category or a data point.

Eligibility is decided from the data that actually came back:

* a column is treated as a measure only when every returned value for it is a
  real number (``bool`` is not a number here), never because of its name;
* when the dataset schema knows a column's kind, a contradiction (a "string"
  column used as a measure) disqualifies it even if the values look numeric;
* a date series is charted only when the backend already returned the rows in
  chronological order, so no reordering is needed to draw a truthful trend;
* a truncated result is charted only for ``top_n``, where "the first N rows"
  is the question being answered.

The module is deliberately free of Streamlit and HTTP imports: it is pure
logic that a view or a test can call directly.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:  # pragma: no cover - typing only
    from frontend.api_client import AskAnalysis

#: A bar chart stops being readable long before the result row limit. Beyond
#: this many categories the table is the honest presentation.
MAX_BAR_CATEGORIES: Final[int] = 30

#: A line chart over more points than this is a texture, not a trend.
MAX_LINE_POINTS: Final[int] = 200

#: Result columns whose values are text, for the table's column configuration.
_GROUPED_OPERATIONS: Final[frozenset[str]] = frozenset({"group_by", "top_n"})


class ChartKind(StrEnum):
    """The two chart shapes the frontend can draw truthfully."""

    BAR = "bar"
    LINE = "line"


@dataclass(frozen=True, slots=True)
class ChartSpec:
    """One chart, described by the exact rows it will draw.

    ``records`` holds only the two charted fields per row, copied from the
    backend's rows. No value is computed, rounded, or defaulted.
    """

    kind: ChartKind
    x_field: str
    y_field: str
    x_label: str
    y_label: str
    records: tuple[dict[str, Any], ...]

    @property
    def title(self) -> str:
        """A short description of what the chart shows."""

        return f"{self.y_field} by {self.x_field}"


@dataclass(frozen=True, slots=True)
class ChartPlan:
    """A chart to draw, or the reason no chart is drawn.

    ``spec`` and ``note`` are mutually exclusive in practice: a note either
    explains why a result is not chartable, or qualifies a chart that is.
    """

    spec: ChartSpec | None
    note: str | None = None


def result_columns(rows: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    """The result's columns, in the order the backend first returned them.

    Rows are objects, so the order comes from their keys. A union is used
    rather than the first row's keys so a later row with an extra column is
    still displayed instead of being silently dropped.
    """

    ordered: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if isinstance(key, str) and key not in seen:
                seen.add(key)
                ordered.append(key)
    return tuple(ordered)


def _is_number(value: object) -> bool:
    """True for a finite real number. ``bool`` is excluded on purpose."""

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if isinstance(value, float) and not math.isfinite(value):
        return False
    return True


def _is_scalar(value: object) -> bool:
    """True for a value that can label a bar without inventing text."""

    return isinstance(value, (str, int, float, bool)) and not (
        isinstance(value, float) and not math.isfinite(value)
    )


def _complete(rows: Sequence[Mapping[str, Any]], field: str) -> bool:
    return all(field in row for row in rows)


def _numeric_measure(
    rows: Sequence[Mapping[str, Any]],
    columns: Sequence[str],
    excluded: frozenset[str],
    kinds: Mapping[str, str],
) -> str | None:
    """The first column that is numerically complete, by value and by schema."""

    for name in columns:
        if name in excluded:
            continue
        known_kind = kinds.get(name)
        if known_kind is not None and known_kind != "numeric":
            continue
        if not _complete(rows, name):
            continue
        if all(_is_number(row[name]) for row in rows):
            return name
    return None


def _bar(
    rows: Sequence[Mapping[str, Any]],
    *,
    x_field: str,
    y_field: str,
) -> ChartSpec:
    """Build a bar spec from exactly the two charted fields of each row."""

    return ChartSpec(
        kind=ChartKind.BAR,
        x_field=x_field,
        y_field=y_field,
        x_label=x_field,
        y_label=y_field,
        records=tuple(
            {x_field: row[x_field], y_field: row[y_field]} for row in rows
        ),
    )


def _truncation_note(analysis: "AskAnalysis") -> str | None:
    """Explain a truncated result, or allow a chart when truncation is the point."""

    if not analysis.truncated:
        return None
    if analysis.operation == "top_n":
        return (
            f"The chart shows the first {analysis.result_row_count} rows the "
            f"backend returned for this top-N question."
        )
    return (
        "The result was truncated by the backend, so a chart could "
        "misrepresent the complete result. The rows above are all that "
        "were returned."
    )


def _line_plan(
    analysis: "AskAnalysis",
    kinds: Mapping[str, str],
    columns: Sequence[str],
) -> ChartPlan:
    """A trend line over a date-grouped result, in the backend's own order."""

    truncation = _truncation_note(analysis)
    if truncation is not None:
        return ChartPlan(None, truncation)

    grouping = analysis.date_grouping
    if grouping is None:  # pragma: no cover - guarded by the caller
        return ChartPlan(None, None)

    alias = f"{grouping.column}_{grouping.granularity}"
    rows = analysis.rows
    if alias not in columns or not _complete(rows, alias):
        return ChartPlan(
            None, "The date-grouped column is not present in the result."
        )

    x_values = [row[alias] for row in rows]
    if not all(isinstance(value, str) for value in x_values):
        return ChartPlan(None, "The date-grouped values are not dates.")
    if len(x_values) < 2:
        return ChartPlan(None, "A single period is not a trend.")
    if len(x_values) > MAX_LINE_POINTS:
        return ChartPlan(
            None,
            f"The result has {len(x_values)} periods, which is too many for a "
            "readable chart.",
        )
    if any(previous > current for previous, current in zip(x_values, x_values[1:])):
        return ChartPlan(
            None,
            "The rows are not in chronological order, so no trend line is drawn.",
        )

    excluded = frozenset(analysis.group_by) | {alias}
    y_field = _numeric_measure(rows, columns, excluded, kinds)
    if y_field is None:
        return ChartPlan(None, "No numeric measure is available to plot.")

    return ChartPlan(
        ChartSpec(
            kind=ChartKind.LINE,
            x_field=alias,
            y_field=y_field,
            x_label=alias,
            y_label=y_field,
            records=tuple(
                {alias: row[alias], y_field: row[y_field]} for row in rows
            ),
        ),
        "Chart drawn from the result rows the backend returned.",
    )


def _missing_values_plan(
    analysis: "AskAnalysis",
    columns: Sequence[str],
) -> ChartPlan:
    """Missing counts per column, a categorical comparison by construction."""

    truncation = _truncation_note(analysis)
    if truncation is not None:
        return ChartPlan(None, truncation)

    rows = analysis.rows
    if "column" not in columns or "missing_count" not in columns:
        return ChartPlan(None, "The missing-value result has no countable column.")
    if len(rows) > MAX_BAR_CATEGORIES:
        return ChartPlan(
            None,
            f"The result covers {len(rows)} columns, which is too many for a "
            "readable chart.",
        )
    if not all(isinstance(row["column"], str) for row in rows):
        return ChartPlan(None, "The reported column names are not text.")
    if not all(_is_number(row["missing_count"]) for row in rows):
        return ChartPlan(None, "The missing counts are not numeric.")
    if len({row["column"] for row in rows}) != len(rows):
        return ChartPlan(
            None,
            "The result repeats a column, so a bar chart would combine them.",
        )

    spec = _bar(rows, x_field="column", y_field="missing_count")
    return ChartPlan(
        spec,
        "Chart drawn from the result rows the backend returned.",
    )


def _group_plan(
    analysis: "AskAnalysis",
    kinds: Mapping[str, str],
    columns: Sequence[str],
) -> ChartPlan:
    """A bar chart of one measure across the first grouping key."""

    truncation = _truncation_note(analysis)
    if truncation is not None and analysis.operation != "top_n":
        return ChartPlan(None, truncation)

    rows = analysis.rows
    x_field = next(
        (
            name
            for name in analysis.group_by
            if name in columns and _complete(rows, name)
        ),
        None,
    )
    if x_field is None:
        return ChartPlan(
            None, "The grouping column is not present in the result."
        )
    if kinds.get(x_field) == "datetime":
        return ChartPlan(
            None, "A date grouping is shown as a trend, not as bars."
        )
    if not all(_is_scalar(row[x_field]) for row in rows):
        return ChartPlan(None, "The grouping values are not single values.")
    if len({row[x_field] for row in rows}) != len(rows):
        return ChartPlan(
            None, "The result repeats a group, so a bar chart would combine them."
        )
    if len(rows) > MAX_BAR_CATEGORIES:
        return ChartPlan(
            None,
            f"The result has {len(rows)} categories, which is too many for a "
            "readable chart.",
        )

    excluded = frozenset(analysis.group_by)
    y_field = _numeric_measure(rows, columns, excluded, kinds)
    if y_field is None:
        return ChartPlan(None, "No numeric measure is available to plot.")

    spec = _bar(rows, x_field=x_field, y_field=y_field)
    return ChartPlan(
        spec,
        truncation or "Chart drawn from the result rows the backend returned.",
    )


def plan_chart(
    analysis: "AskAnalysis",
    schema_kinds: Mapping[str, str] | None = None,
) -> ChartPlan:
    """Choose the one chart this result supports, or explain why none is drawn.

    ``schema_kinds`` maps a dataset column name to the kind the backend
    reports for it (``numeric``, ``datetime``, ``boolean``, ``string``).
    Derived result columns (aggregates, date aliases) are not in it; their
    eligibility is decided from the returned values alone.
    """

    rows = analysis.rows
    if not rows:
        return ChartPlan(None, None)

    kinds = schema_kinds or {}
    columns = result_columns(rows)
    if len(columns) < 2:
        return ChartPlan(None, None)

    if analysis.date_grouping is not None:
        return _line_plan(analysis, kinds, columns)
    if analysis.operation == "missing_values":
        return _missing_values_plan(analysis, columns)
    if analysis.operation in _GROUPED_OPERATIONS and analysis.group_by:
        return _group_plan(analysis, kinds, columns)
    return ChartPlan(None, None)


__all__ = [
    "MAX_BAR_CATEGORIES",
    "MAX_LINE_POINTS",
    "ChartKind",
    "ChartPlan",
    "ChartSpec",
    "plan_chart",
    "result_columns",
]
