"""Compile a validated analysis plan into parameterized DuckDB SQL.

Security model
--------------
The compiler is the only place that produces SQL. It never concatenates
caller-supplied text:

* Identifiers come from a plan that was already matched against the dataset's
  exact column allowlist, and they are additionally double-quoted with internal
  quotes doubled.
* Every value is bound as a positional parameter (``?``).
* Function names, operators, date granularities, sort directions and the row
  limit are selected from closed allowlists defined in this module.
* The statement is always a single ``SELECT`` (or ``WITH ... SELECT``). There is
  no path that emits DDL, DML, ``ATTACH``, ``COPY``, ``PRAGMA`` or a second
  statement.

NULL semantics
--------------
SQL three-valued logic is preserved rather than hidden:

* ``IN`` matches only rows where the column equals a listed value; a NULL
  column never matches.
* ``NOT IN`` matches only rows where the column is non-NULL and differs from
  every listed value. A NULL column evaluates to NULL, which is not TRUE, so it
  is excluded. This is the documented product contract, not an accident.
* ``ne`` compiles to ``IS DISTINCT FROM`` so NULL is treated as a value and the
  comparison is total.
* ``contains``/``starts_with`` on a NULL column yield NULL and are excluded.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Sequence

from datapilot.analysis.plan import (
    AnalysisPlan,
    Filter,
    aggregation_alias,
    date_grouping_alias,
    output_column_names,
)
from datapilot.analysis.validation import ColumnInfo, parse_iso_datetime
from datapilot.core.errors import InvalidAnalysisPlanError

_AGGREGATE_TEMPLATES: dict[str, str] = {
    "count": "COUNT({arg})",
    "count_distinct": "COUNT(DISTINCT {arg})",
    "sum": "SUM({arg})",
    "average": "AVG({arg})",
    "median": "MEDIAN({arg})",
    "min": "MIN({arg})",
    "max": "MAX({arg})",
}

_COMPARISON_OPERATORS: dict[str, str] = {
    "eq": "=",
    "gt": ">",
    "gte": ">=",
    "lt": "<",
    "lte": "<=",
}

_DATE_GRANULARITIES = frozenset({"day", "week", "month", "quarter", "year"})


@dataclass(frozen=True, slots=True)
class CompiledQuery:
    """A single parameterized statement plus the metadata needed to explain it."""

    sql: str
    parameters: tuple[Any, ...]
    where_sql: str
    where_parameters: tuple[Any, ...]
    output_columns: tuple[str, ...]
    columns_used: tuple[str, ...]
    order_by: tuple[tuple[str, str], ...]
    #: ``"rows"`` for tabular results, ``"missing"`` for the single-row
    #: per-column null-count aggregate that the engine reshapes.
    shape: str = "rows"
    #: Column order for the ``"missing"`` shape.
    missing_columns: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class OrderTerm:
    """One term of the ordering a plan compiles to, as data.

    Consumers outside this module need the ranking term (which column, which
    direction) without parsing SQL or evidence prose. :func:`effective_ordering`
    produces these from the same function that builds the ``ORDER BY`` clause,
    so the two can never disagree.

    Null placement is deliberately not represented. It is not emitted in the
    SQL, and it does not affect whether the first ordered row is the extreme:
    a non-null first row is the extreme under either null policy.
    """

    column: str
    direction: Literal["asc", "desc"]


def quote_identifier(name: str) -> str:
    """Quote an identifier for DuckDB, doubling embedded quotes."""

    return '"' + name.replace('"', '""') + '"'


def _coerce_value(kind: str, value: Any) -> Any:
    """Convert a validated filter value into the parameter type DuckDB expects."""

    if kind == "datetime":
        return parse_iso_datetime(value)
    if kind == "numeric":
        return value
    if kind == "boolean":
        return value
    return value if isinstance(value, str) else str(value)


def _compile_filter(
    condition: Filter, lookup: dict[str, ColumnInfo]
) -> tuple[str, list[Any]]:
    column = lookup[condition.column]
    identifier = quote_identifier(column.name)
    operator = condition.operator

    if operator == "is_null":
        return f"{identifier} IS NULL", []
    if operator == "is_not_null":
        return f"{identifier} IS NOT NULL", []

    if operator in {"in", "not_in"}:
        values = [_coerce_value(column.kind, item) for item in condition.value]
        placeholders = ", ".join("?" for _ in values)
        keyword = "IN" if operator == "in" else "NOT IN"
        return f"{identifier} {keyword} ({placeholders})", values

    if operator == "between":
        low, high = (
            _coerce_value(column.kind, item) for item in condition.value
        )
        return f"{identifier} BETWEEN ? AND ?", [low, high]

    if operator == "contains":
        return f"strpos(CAST({identifier} AS VARCHAR), ?) > 0", [condition.value]

    if operator == "starts_with":
        return f"starts_with(CAST({identifier} AS VARCHAR), ?)", [condition.value]

    if operator == "ne":
        return f"{identifier} IS DISTINCT FROM ?", [
            _coerce_value(column.kind, condition.value)
        ]

    try:
        comparison = _COMPARISON_OPERATORS[operator]
    except KeyError:  # pragma: no cover - closed enum is enforced by the schema
        raise InvalidAnalysisPlanError(
            f"Filter operator '{operator}' is not supported."
        ) from None
    return f"{identifier} {comparison} ?", [
        _coerce_value(column.kind, condition.value)
    ]


def _compile_where(
    plan: AnalysisPlan, lookup: dict[str, ColumnInfo]
) -> tuple[str, tuple[Any, ...]]:
    if not plan.filters:
        return "", ()
    clauses: list[str] = []
    parameters: list[Any] = []
    for condition in plan.filters:
        clause, values = _compile_filter(condition, lookup)
        clauses.append(clause)
        parameters.extend(values)
    return " WHERE " + " AND ".join(clauses), tuple(parameters)


def _aggregate_expression(function: str, column: str | None) -> str:
    template = _AGGREGATE_TEMPLATES[function]
    argument = "*" if column is None else quote_identifier(column)
    return template.format(arg=argument)


def _group_expressions(plan: AnalysisPlan) -> list[str]:
    expressions = [quote_identifier(name) for name in plan.group_by]
    if plan.date_grouping is not None:
        granularity = plan.date_grouping.granularity
        if granularity not in _DATE_GRANULARITIES:  # pragma: no cover - schema-enforced
            raise InvalidAnalysisPlanError(
                f"Date granularity '{granularity}' is not supported."
            )
        expressions.append(
            f"date_trunc('{granularity}', "
            f"{quote_identifier(plan.date_grouping.column)})"
        )
    return expressions


def _columns_used(plan: AnalysisPlan) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()

    def add(name: str | None) -> None:
        if name is not None and name not in seen:
            seen.add(name)
            ordered.append(name)

    for condition in plan.filters:
        add(condition.column)
    if plan.column is not None:
        add(plan.column)
    if plan.second_column is not None:
        add(plan.second_column)
    for name in plan.group_by:
        add(name)
    if plan.date_grouping is not None:
        add(plan.date_grouping.column)
    for aggregation in plan.aggregations:
        add(aggregation.column)
    return tuple(ordered)


def _group_keys(plan: AnalysisPlan) -> list[str]:
    """Return the ordered grouping output columns for a grouped plan."""

    keys: list[str] = list(plan.group_by)
    if plan.date_grouping is not None:
        keys.append(date_grouping_alias(plan.date_grouping))
    return keys


def _effective_sort(plan: AnalysisPlan) -> tuple[tuple[str, str], ...]:
    """Return a deterministic total order for the result.

    Explicit sort keys win and keep their direction and priority. ``top_n``
    without an explicit order ranks by its first aggregate descending, which
    is the natural reading of "top N". Because that primary ranking can tie,
    missing grouping columns are appended ascending as tie-breakers so the
    selected rows and their order are stable across runs. Other grouped
    operations keep their existing group-key ordering.
    """

    if plan.operation == "top_n":
        if plan.sort:
            terms = [(spec.column, spec.direction) for spec in plan.sort]
        elif plan.aggregations:
            first = plan.aggregations[0]
            terms = [(aggregation_alias(first.function, first.column), "desc")]
        else:  # pragma: no cover - the plan schema requires an aggregation
            terms = []
        used = {name for name, _ in terms}
        for name in _group_keys(plan):
            if name not in used:
                terms.append((name, "asc"))
                used.add(name)
        return tuple(terms)

    if plan.sort:
        return tuple((spec.column, spec.direction) for spec in plan.sort)
    if plan.group_by or plan.date_grouping is not None:
        return tuple((key, "asc") for key in _group_keys(plan))
    return ()


def effective_ordering(plan: AnalysisPlan) -> tuple[OrderTerm, ...]:
    """Return the ordering :func:`compile_plan` will emit, as structured terms.

    This is an adapter over :func:`_effective_sort`, not a second
    implementation: the ranking term, the tie-breakers, and the caller's
    override behaviour are all decided in exactly one place. The first term is
    the ranking term; later terms only break ties.
    """

    return tuple(
        OrderTerm(column=column, direction=direction)
        for column, direction in _effective_sort(plan)
    )


def _compile_missing_values(
    plan: AnalysisPlan,
    lookup: dict[str, ColumnInfo],
    where_sql: str,
    where_parameters: tuple[Any, ...],
) -> CompiledQuery:
    """Count nulls for every target column in a single table scan.

    One aggregate row is produced (``__total`` plus one ``__m<n>`` per column)
    and reshaped by the engine. A per-column ``UNION ALL`` would be quadratic in
    the column count and exhausts memory on wide datasets.
    """

    targets = tuple([plan.column] if plan.column is not None else list(lookup))
    aggregates = [
        f'COUNT(CASE WHEN {quote_identifier(name)} IS NULL THEN 1 END) AS "__m{index}"'
        for index, name in enumerate(targets)
    ]
    sql = (
        "WITH filtered AS (SELECT * FROM dataset{where}) "
        'SELECT COUNT(*) AS "__total", {aggregates} FROM filtered'
    ).format(where=where_sql, aggregates=", ".join(aggregates))

    return CompiledQuery(
        sql=sql,
        parameters=where_parameters,
        where_sql=where_sql,
        where_parameters=where_parameters,
        output_columns=output_column_names(plan),
        columns_used=_columns_used(plan),
        order_by=(),
        shape="missing",
        missing_columns=targets,
    )


def compile_plan(
    plan: AnalysisPlan, columns: Sequence[ColumnInfo]
) -> CompiledQuery:
    """Compile a validated plan. Raises ``InvalidAnalysisPlanError`` on any gap."""

    lookup = {column.name: column for column in columns}
    where_sql, where_parameters = _compile_where(plan, lookup)

    if plan.operation == "missing_values":
        return _compile_missing_values(plan, lookup, where_sql, where_parameters)

    if plan.operation == "count_rows":
        # A scalar aggregate returns exactly one row, so no LIMIT is needed.
        sql = f'SELECT COUNT(*) AS "row_count" FROM dataset{where_sql}'
        return CompiledQuery(
            sql=sql,
            parameters=where_parameters,
            where_sql=where_sql,
            where_parameters=where_parameters,
            output_columns=output_column_names(plan),
            columns_used=_columns_used(plan),
            order_by=(),
        )

    if plan.operation in {"group_by", "top_n"}:
        return _compile_grouped(plan, where_sql, where_parameters)

    return _compile_single_value(plan, where_sql, where_parameters)


def _compile_single_value(
    plan: AnalysisPlan,
    where_sql: str,
    where_parameters: tuple[Any, ...],
) -> CompiledQuery:
    alias = aggregation_alias(
        plan.operation, plan.column, plan.second_column
    )
    parameters = where_parameters
    if plan.operation in {"stddev", "variance"}:
        if plan.column is None:
            raise InvalidAnalysisPlanError(
                f"operation '{plan.operation}' requires a column"
            )
        prefix = "stddev" if plan.operation == "stddev" else "var"
        suffix = "samp" if plan.sample is not False else "pop"
        expression = f"{prefix}_{suffix}({quote_identifier(plan.column)})"
    elif plan.operation == "percentile":
        if plan.column is None or plan.percentile is None:
            raise InvalidAnalysisPlanError(
                "operation 'percentile' requires a column and percentile"
            )
        expression = (
            f"CAST(quantile_cont({quote_identifier(plan.column)}, ?) AS DOUBLE)"
        )
        # The SELECT placeholder precedes WHERE placeholders in SQL order.
        parameters = (float(plan.percentile) / 100.0, *where_parameters)
    elif plan.operation == "correlation":
        if plan.column is None or plan.second_column is None:
            raise InvalidAnalysisPlanError(
                "operation 'correlation' requires two columns"
            )
        expression = (
            f"CORR({quote_identifier(plan.column)}, "
            f"{quote_identifier(plan.second_column)})"
        )
    else:
        expression = _aggregate_expression(plan.operation, plan.column)
    # A scalar aggregate returns exactly one row, so no LIMIT is needed.
    sql = (
        f'SELECT {expression} AS {quote_identifier(alias)} '
        f"FROM dataset{where_sql}"
    )
    return CompiledQuery(
        sql=sql,
        parameters=parameters,
        where_sql=where_sql,
        where_parameters=where_parameters,
        output_columns=output_column_names(plan),
        columns_used=_columns_used(plan),
        order_by=(),
    )


def _compile_grouped(
    plan: AnalysisPlan,
    where_sql: str,
    where_parameters: tuple[Any, ...],
) -> CompiledQuery:
    select_items: list[str] = [
        f"{quote_identifier(name)} AS {quote_identifier(name)}"
        for name in plan.group_by
    ]
    if plan.date_grouping is not None:
        grouping = plan.date_grouping
        alias = date_grouping_alias(grouping)
        select_items.append(
            f"date_trunc('{grouping.granularity}', "
            f"{quote_identifier(grouping.column)}) AS {quote_identifier(alias)}"
        )
    for aggregation in plan.aggregations:
        alias = aggregation_alias(aggregation.function, aggregation.column)
        select_items.append(
            f"{_aggregate_expression(aggregation.function, aggregation.column)} "
            f"AS {quote_identifier(alias)}"
        )

    group_expressions = _group_expressions(plan)
    order_by = _effective_sort(plan)

    sql = (
        f"SELECT {', '.join(select_items)} FROM dataset{where_sql}"
        f" GROUP BY {', '.join(group_expressions)}"
    )
    if order_by:
        ordering = ", ".join(
            f"{quote_identifier(alias)} {direction.upper()}"
            for alias, direction in order_by
        )
        sql += f" ORDER BY {ordering}"
    sql += f" LIMIT {plan.limit + 1}"

    return CompiledQuery(
        sql=sql,
        parameters=where_parameters,
        where_sql=where_sql,
        where_parameters=where_parameters,
        output_columns=output_column_names(plan),
        columns_used=_columns_used(plan),
        order_by=order_by,
    )
