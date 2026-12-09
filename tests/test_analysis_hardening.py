"""Regression tests for the hardened analysis pipeline.

Covers strict filter typing, non-finite rejection, ISO-8601 date contracts,
``not_in`` semantics, compiler SQL structure, worker/connection lifecycle under
timeout, bounded concurrency, and result metadata invariants.
"""

from __future__ import annotations

import json
import math
import threading
import time

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from datapilot.analysis.compiler import CompiledQuery, compile_plan
from datapilot.analysis.engine import (
    AnalysisEngine,
    _AnalysisJob,
    _is_safe_statement,
    prepare_frame,
)
from datapilot.analysis.plan import (
    MAX_RESULT_ROWS,
    MAX_SAFE_FILTER_INTEGER,
    AnalysisPlan,
    Filter,
    is_finite_number,
    is_supported_integer,
)
from datapilot.analysis.results import (
    AnalysisResult,
    AppliedFilter,
    ExecutionMetadata,
)
from datapilot.analysis.validation import (
    describe_columns,
    parse_iso_datetime,
    validate_plan,
)
from datapilot.api.app import create_app
from datapilot.core.errors import (
    AnalysisCapacityError,
    AnalysisExecutionError,
    AnalysisTimeoutError,
    InvalidAnalysisPlanError,
)
from datapilot.core.settings import Settings

DATASET_ID = "0123456789abcdef0123456789abcdef"


def _engine(**overrides: object) -> AnalysisEngine:
    return AnalysisEngine(Settings(_env_file=None, **overrides))


def _run(frame: pd.DataFrame, **plan: object):
    return _engine().execute(DATASET_ID, frame, AnalysisPlan(**plan))


@pytest.fixture()
def sales() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.Series(
                ["north", "north", "south", "south", "east"], dtype="string"
            ),
            "amount": [10.5, 20.0, 5.0, 15.0, 7.5],
            "order_date": pd.to_datetime(
                ["2024-01-05", "2024-01-20", "2024-02-01", "2024-02-15", "2024-03-01"]
            ),
            "active": pd.Series([True, False, True, False, True], dtype="boolean"),
        }
    )


@pytest.fixture()
def nullable() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.Series(["north", "south", None], dtype="string"),
            "amount": [1.0, 2.0, 3.0],
        }
    )


# ==========================================================================
# 1. Filter schema: strict typing, non-finite rejection, not_in
# ==========================================================================


def test_filter_rejects_non_strict_scalar_types() -> None:
    with pytest.raises(ValidationError):
        Filter(column="region", operator="eq", value=b"north")
    with pytest.raises(ValidationError):
        Filter(column=1, operator="eq", value="north")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        Filter(column="region", operator="eq", value=["north"], extra=1)  # type: ignore[call-arg]


def test_filter_accepts_exact_scalar_types() -> None:
    assert Filter(column="a", operator="eq", value=1).value == 1
    assert Filter(column="a", operator="eq", value=1.5).value == 1.5
    assert Filter(column="a", operator="eq", value=True).value is True
    assert Filter(column="a", operator="eq", value="x").value == "x"


def test_plan_limit_is_not_coerced_from_float_or_bool() -> None:
    with pytest.raises(ValidationError):
        AnalysisPlan(operation="count_rows", limit=100.0)  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        AnalysisPlan(operation="count_rows", limit=True)  # type: ignore[arg-type]


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_single_value_is_rejected(bad: float) -> None:
    with pytest.raises(ValidationError, match="finite"):
        Filter(column="amount", operator="eq", value=bad)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_list_member_is_rejected(bad: float) -> None:
    with pytest.raises(ValidationError, match="finite"):
        Filter(column="amount", operator="in", value=[1.0, bad])
    with pytest.raises(ValidationError, match="finite"):
        Filter(column="amount", operator="not_in", value=[bad])
    with pytest.raises(ValidationError, match="finite"):
        Filter(column="amount", operator="between", value=[bad, 1.0])


def test_finite_number_helper() -> None:
    assert is_finite_number(1)
    assert is_finite_number(1.5)
    assert not is_finite_number(math.nan)
    assert not is_finite_number(math.inf)
    assert not is_finite_number(True)
    assert not is_finite_number("1")


@pytest.mark.parametrize(
    ("operator", "value"),
    [
        ("eq", MAX_SAFE_FILTER_INTEGER + 1),
        ("eq", -(MAX_SAFE_FILTER_INTEGER + 1)),
        ("in", [MAX_SAFE_FILTER_INTEGER + 1, 1]),
        ("in", [1, -(MAX_SAFE_FILTER_INTEGER + 1)]),
        ("not_in", [MAX_SAFE_FILTER_INTEGER + 1]),
        ("not_in", [-(MAX_SAFE_FILTER_INTEGER + 1)]),
        ("between", [0, MAX_SAFE_FILTER_INTEGER + 1]),
        ("between", [-(MAX_SAFE_FILTER_INTEGER + 1), 0]),
    ],
)
def test_filter_model_rejects_out_of_range_integers(
    operator: str, value: object
) -> None:
    """The Pydantic model rejects huge ints before any dataset validation."""

    with pytest.raises(ValidationError, match="integers within"):
        Filter.model_validate(
            {"column": "amount", "operator": operator, "value": value}
        )


@pytest.mark.parametrize(
    ("operator", "value"),
    [
        ("eq", MAX_SAFE_FILTER_INTEGER),
        ("eq", -MAX_SAFE_FILTER_INTEGER),
        ("in", [MAX_SAFE_FILTER_INTEGER]),
        ("in", [-MAX_SAFE_FILTER_INTEGER]),
        ("not_in", [MAX_SAFE_FILTER_INTEGER]),
        ("not_in", [-MAX_SAFE_FILTER_INTEGER]),
        ("between", [0, MAX_SAFE_FILTER_INTEGER]),
        ("between", [-MAX_SAFE_FILTER_INTEGER, 0]),
    ],
)
def test_filter_model_accepts_exact_integer_boundaries(
    operator: str, value: object
) -> None:
    condition = Filter.model_validate(
        {"column": "amount", "operator": operator, "value": value}
    )
    assert condition.value == value


def test_filter_model_does_not_treat_booleans_as_integers() -> None:
    """Booleans are a separate scalar kind and must not hit the int boundary."""

    for operator, value in (
        ("eq", True),
        ("eq", False),
        ("in", [True, False]),
        ("not_in", [True]),
        ("between", [True, False]),
    ):
        condition = Filter.model_validate(
            {"column": "active", "operator": operator, "value": value}
        )
        assert condition.value == value


def test_not_in_is_supported_and_mirrors_in_constraints() -> None:
    accepted = Filter(column="region", operator="not_in", value=["north", "south"])
    assert accepted.value == ["north", "south"]

    with pytest.raises(ValidationError, match="at least one"):
        Filter(column="region", operator="not_in", value=[])
    with pytest.raises(ValidationError, match="at most"):
        Filter(column="region", operator="not_in", value=[f"v{i}" for i in range(51)])
    with pytest.raises(ValidationError, match="null"):
        Filter(column="region", operator="not_in", value=["north", None])
    with pytest.raises(ValidationError, match="one kind"):
        Filter(column="region", operator="not_in", value=["north", 1])
    with pytest.raises(ValidationError, match="list"):
        Filter(column="region", operator="not_in", value="north")


def test_between_requires_two_non_null_same_kind_values() -> None:
    assert Filter(column="a", operator="between", value=[1, 2]).value == [1, 2]
    with pytest.raises(ValidationError, match="exactly two"):
        Filter(column="a", operator="between", value=[1])
    with pytest.raises(ValidationError, match="exactly two"):
        Filter(column="a", operator="between", value=[1, 2, 3])
    with pytest.raises(ValidationError, match="null"):
        Filter(column="a", operator="between", value=[1, None])
    with pytest.raises(ValidationError, match="one kind"):
        Filter(column="a", operator="between", value=[1, "2"])


# ==========================================================================
# 2. Dataset-aware validation
# ==========================================================================


def test_reversed_numeric_between_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="lower bound"):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": "amount", "operator": "between", "value": [20.0, 5.0]}],
        )


def test_reversed_datetime_between_is_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="earlier bound"):
        _run(
            sales,
            operation="count_rows",
            filters=[
                {
                    "column": "order_date",
                    "operator": "between",
                    "value": ["2024-03-01", "2024-01-01"],
                }
            ],
        )


def test_equal_between_bounds_are_allowed(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="count_rows",
        filters=[{"column": "amount", "operator": "between", "value": [10.5, 10.5]}],
    )
    assert result.rows == [{"row_count": 1}]


@pytest.mark.parametrize(
    "value",
    [
        "2024-01",  # month only: ambiguous
        "01/02/2024",  # locale order: ambiguous
        "2024-13-01",  # invalid month
        "2024-02-30",  # invalid day
        "2024-01-01T10:00:00Z",  # timezone offset: not supported
        "2024-01-01T10:00:00+02:00",
        "2024-01-01 10:00",  # space separator: not part of the contract
        "last tuesday",
        "1700000000",
        "",
    ],
)
def test_unsupported_date_strings_are_rejected(
    sales: pd.DataFrame, value: str
) -> None:
    with pytest.raises(InvalidAnalysisPlanError):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": "order_date", "operator": "eq", "value": value}],
        )


@pytest.mark.parametrize(
    "value",
    [
        "2024-01-01",
        "2024-01-01T10:30",
        "2024-01-01T10:30:15",
        "2024-01-01T10:30:15.123456",
    ],
)
def test_supported_iso_date_strings_are_accepted(
    sales: pd.DataFrame, value: str
) -> None:
    result = _run(
        sales,
        operation="count_rows",
        filters=[{"column": "order_date", "operator": "gte", "value": value}],
    )
    assert result.rows[0]["row_count"] >= 0


def test_parse_iso_datetime_is_naive_and_exact() -> None:
    parsed = parse_iso_datetime("2024-02-29")
    assert (parsed.year, parsed.month, parsed.day) == (2024, 2, 29)
    assert parsed.tzinfo is None

    with pytest.raises(InvalidAnalysisPlanError):
        parse_iso_datetime("2023-02-29")


def test_not_in_is_validated_against_column_kind(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="does not exist"):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": "nope", "operator": "not_in", "value": ["a"]}],
        )
    with pytest.raises(InvalidAnalysisPlanError, match="numeric"):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": "amount", "operator": "not_in", "value": ["a"]}],
        )


@pytest.mark.parametrize(
    ("column", "operator", "value"),
    [
        ("active", "gt", 1),  # ordering a boolean has no meaning
        ("active", "between", [True, False]),
        ("region", "gt", "north"),  # text ordering depends on collation
        ("region", "between", ["a", "b"]),
        ("amount", "contains", "1"),  # text operator on numeric
        ("amount", "starts_with", "1"),
    ],
)
def test_operator_kind_combinations_without_meaning_are_rejected(
    sales: pd.DataFrame, column: str, operator: str, value: object
) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="no defined meaning"):
        _run(
            sales,
            operation="count_rows",
            filters=[{"column": column, "operator": operator, "value": value}],
        )


def test_non_finite_value_is_rejected_at_dataset_level_too(
    sales: pd.DataFrame,
) -> None:
    """Defense in depth: an unvalidated Filter is still refused by validation."""

    condition = Filter.model_construct(
        column="amount", operator="eq", value=math.nan
    )
    plan = AnalysisPlan.model_construct(
        operation="count_rows",
        column=None,
        aggregations=[],
        group_by=[],
        date_grouping=None,
        filters=[condition],
        sort=[],
        limit=100,
    )

    with pytest.raises(InvalidAnalysisPlanError, match="non-finite"):
        validate_plan(plan, describe_columns(sales))


def test_error_messages_do_not_echo_filter_values(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError) as excinfo:
        _run(
            sales,
            operation="count_rows",
            filters=[
                {
                    "column": "order_date",
                    "operator": "eq",
                    "value": "secret-not-a-date",
                }
            ],
        )

    assert "secret-not-a-date" not in str(excinfo.value)


def test_duplicate_aggregation_aliases_are_rejected(sales: pd.DataFrame) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="duplicate result column"):
        _run(
            sales,
            operation="group_by",
            group_by=["region"],
            aggregations=[
                {"function": "sum", "column": "amount"},
                {"function": "sum", "column": "amount"},
            ],
        )


def test_group_by_column_colliding_with_aggregation_alias_is_rejected() -> None:
    # A dataset column named exactly like a generated alias must not silently
    # overwrite that aggregate in the result frame.
    frame = pd.DataFrame(
        {
            "region": pd.Series(["n", "s"], dtype="string"),
            "amount": [1.0, 2.0],
            "sum_amount": [3.0, 4.0],
        }
    )

    with pytest.raises(InvalidAnalysisPlanError, match="duplicate result column"):
        _run(
            frame,
            operation="group_by",
            group_by=["sum_amount"],
            aggregations=[{"function": "sum", "column": "amount"}],
        )


def test_group_by_column_colliding_with_date_alias_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "when": pd.to_datetime(["2024-01-01", "2024-02-01"]),
            "when_month": ["x", "y"],
        }
    )

    with pytest.raises(InvalidAnalysisPlanError, match="duplicate result column"):
        _run(
            frame,
            operation="group_by",
            group_by=["when_month"],
            date_grouping={"column": "when", "granularity": "month"},
            aggregations=[{"function": "count"}],
        )


# ==========================================================================
# 3. Compiler: not_in, NULL semantics, SQL structure
# ==========================================================================


def test_not_in_compiles_to_parameterized_sql(sales: pd.DataFrame) -> None:
    compiled = compile_plan(
        AnalysisPlan(
            operation="count_rows",
            filters=[
                {"column": "region", "operator": "not_in", "value": ["north", "east"]}
            ],
        ),
        describe_columns(sales),
    )

    assert 'NOT IN (?, ?)' in compiled.sql
    assert "north" not in compiled.sql
    assert len(compiled.parameters) == 2


def test_not_in_excludes_null_rows(nullable: pd.DataFrame) -> None:
    result = _run(
        nullable,
        operation="count_rows",
        filters=[{"column": "region", "operator": "not_in", "value": ["north"]}],
    )

    # Only "south" matches; the NULL row is not a match for NOT IN.
    assert result.rows == [{"row_count": 1}]
    assert result.matched_row_count == 1


def test_in_excludes_null_rows(nullable: pd.DataFrame) -> None:
    result = _run(
        nullable,
        operation="count_rows",
        filters=[{"column": "region", "operator": "in", "value": ["north"]}],
    )

    assert result.rows == [{"row_count": 1}]


def test_ne_is_total_and_includes_null(nullable: pd.DataFrame) -> None:
    """``ne`` uses IS DISTINCT FROM, so NULL counts as different."""

    result = _run(
        nullable,
        operation="count_rows",
        filters=[{"column": "region", "operator": "ne", "value": "north"}],
    )

    assert result.rows == [{"row_count": 2}]


def test_not_in_with_datetime_values_binds_datetimes(sales: pd.DataFrame) -> None:
    compiled = compile_plan(
        AnalysisPlan(
            operation="count_rows",
            filters=[
                {
                    "column": "order_date",
                    "operator": "not_in",
                    "value": ["2024-01-05", "2024-01-20"],
                }
            ],
        ),
        describe_columns(sales),
    )

    assert all(hasattr(value, "year") for value in compiled.parameters)


def test_scalar_aggregates_have_no_limit_clause(sales: pd.DataFrame) -> None:
    columns = describe_columns(sales)

    for plan in (
        AnalysisPlan(operation="count_rows"),
        AnalysisPlan(operation="sum", column="amount"),
        AnalysisPlan(operation="max", column="order_date"),
    ):
        compiled = compile_plan(plan, columns)
        assert "LIMIT" not in compiled.sql.upper(), plan.operation


def test_grouped_queries_keep_deterministic_order_and_limit(
    sales: pd.DataFrame,
) -> None:
    compiled = compile_plan(
        AnalysisPlan(
            operation="group_by",
            group_by=["region"],
            aggregations=[{"function": "sum", "column": "amount"}],
            limit=5,
        ),
        describe_columns(sales),
    )

    assert "ORDER BY" in compiled.sql.upper()
    assert "LIMIT 6" in compiled.sql.upper()


def test_missing_values_stays_a_single_scan(sales: pd.DataFrame) -> None:
    compiled = compile_plan(
        AnalysisPlan(operation="missing_values"), describe_columns(sales)
    )

    assert compiled.sql.upper().count("FROM FILTERED") == 1
    assert "UNION" not in compiled.sql.upper()


# ==========================================================================
# 3a. Integer filter boundary (IEEE-754 exact-integer range)
# ==========================================================================


def _unvalidated_plan(filters: list[dict[str, object]]) -> AnalysisPlan:
    """Build a plan that bypasses Pydantic so dataset validation can be tested.

    The filter model now rejects oversized integers itself. Constructing it
    with ``model_construct`` keeps these tests focused on the independent
    dataset-aware check, which must still catch such values.
    """

    return AnalysisPlan.model_construct(
        operation="count_rows",
        column=None,
        aggregations=[],
        group_by=[],
        date_grouping=None,
        filters=[Filter.model_construct(**condition) for condition in filters],
        sort=[],
        limit=100,
    )


def test_supported_integer_helper_defines_the_verified_boundary() -> None:
    assert MAX_SAFE_FILTER_INTEGER == 2**53
    assert is_supported_integer(0)
    assert is_supported_integer(MAX_SAFE_FILTER_INTEGER)
    assert is_supported_integer(-MAX_SAFE_FILTER_INTEGER)
    assert not is_supported_integer(MAX_SAFE_FILTER_INTEGER + 1)
    assert not is_supported_integer(-MAX_SAFE_FILTER_INTEGER - 1)
    assert not is_supported_integer(True)
    assert not is_supported_integer(1.0)
    assert not is_supported_integer("1")


@pytest.mark.parametrize(
    "value", [MAX_SAFE_FILTER_INTEGER, -MAX_SAFE_FILTER_INTEGER]
)
def test_boundary_integers_are_accepted_and_execute(
    sales: pd.DataFrame, value: int
) -> None:
    result = _run(
        sales,
        operation="count_rows",
        filters=[{"column": "amount", "operator": "eq", "value": value}],
    )
    assert result.rows == [{"row_count": 0}]


@pytest.mark.parametrize(
    "value",
    [
        MAX_SAFE_FILTER_INTEGER + 1,  # first integer that loses double precision
        -(MAX_SAFE_FILTER_INTEGER + 1),
        2**63,  # still a valid HUGEINT parameter, but unsafe for DOUBLE columns
        -(2**63) - 1,
        2**64,
        2**127,
        10**40,
    ],
)
def test_out_of_range_integer_is_rejected(
    sales: pd.DataFrame, value: int
) -> None:
    """Defense in depth: dataset validation still rejects an unvalidated plan."""

    plan = _unvalidated_plan(
        [{"column": "amount", "operator": "eq", "value": value}]
    )
    with pytest.raises(InvalidAnalysisPlanError, match="supported range"):
        _engine().execute(DATASET_ID, sales, plan)


@pytest.mark.parametrize(
    ("operator", "value"),
    [
        ("in", [1, MAX_SAFE_FILTER_INTEGER + 1]),
        ("in", [-MAX_SAFE_FILTER_INTEGER - 1, 1]),
        ("not_in", [MAX_SAFE_FILTER_INTEGER + 1]),
        ("not_in", [-(MAX_SAFE_FILTER_INTEGER + 1)]),
        ("between", [1, MAX_SAFE_FILTER_INTEGER + 1]),
        ("between", [-MAX_SAFE_FILTER_INTEGER - 1, 1]),
    ],
)
def test_out_of_range_integers_in_list_and_range_filters_are_rejected(
    sales: pd.DataFrame, operator: str, value: list[int]
) -> None:
    """Defense in depth for list and range shapes, bypassing the schema."""

    plan = _unvalidated_plan(
        [{"column": "amount", "operator": operator, "value": value}]
    )
    with pytest.raises(InvalidAnalysisPlanError, match="supported range"):
        _engine().execute(DATASET_ID, sales, plan)


def test_out_of_range_integer_never_reaches_a_connection(
    sales: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _engine()

    def forbidden_connect() -> None:
        raise AssertionError("SQL execution must not start")

    monkeypatch.setattr(engine, "_connect", forbidden_connect)

    plan = _unvalidated_plan(
        [
            {
                "column": "amount",
                "operator": "eq",
                "value": MAX_SAFE_FILTER_INTEGER + 1,
            }
        ]
    )
    with pytest.raises(InvalidAnalysisPlanError):
        engine.execute(DATASET_ID, sales, plan)


# ==========================================================================
# 3b. SQL injection regressions: compiler and execution
# ==========================================================================


_HOSTILE_VALUES = [
    "'; DROP TABLE dataset; --",
    'north" OR "1"="1',
    "north'); DELETE FROM dataset; /*",
    "UNION SELECT * FROM secrets",
    "north--",
    "north; SELECT 1; --",
]


@pytest.mark.parametrize("hostile", _HOSTILE_VALUES)
def test_hostile_filter_value_is_a_parameter_not_sql(
    sales: pd.DataFrame, hostile: str
) -> None:
    plan = AnalysisPlan(
        operation="count_rows",
        filters=[{"column": "region", "operator": "eq", "value": hostile}],
    )
    compiled = compile_plan(plan, describe_columns(sales))

    assert hostile not in compiled.sql
    assert compiled.parameters == (hostile,)
    assert compiled.sql.count("?") == 1
    assert _is_safe_statement(compiled.sql)
    for token in ("DROP", "DELETE", "UNION", "--", "/*"):
        assert token not in compiled.sql.upper()

    result = _engine().execute(DATASET_ID, sales, plan)
    assert result.rows == [{"row_count": 0}]


@pytest.mark.parametrize("operator", ["in", "not_in"])
def test_hostile_list_values_are_parameters_not_sql(
    sales: pd.DataFrame, operator: str
) -> None:
    first = "x'; DROP TABLE dataset; --"
    second = "y-- /* comment */"
    plan = AnalysisPlan(
        operation="count_rows",
        filters=[
            {"column": "region", "operator": operator, "value": [first, second]}
        ],
    )
    compiled = compile_plan(plan, describe_columns(sales))

    assert first not in compiled.sql
    assert second not in compiled.sql
    assert compiled.parameters == (first, second)
    assert compiled.sql.count("?") == 2
    assert _is_safe_statement(compiled.sql)

    result = _engine().execute(DATASET_ID, sales, plan)
    expected = 0 if operator == "in" else len(sales)
    assert result.rows == [{"row_count": expected}]


@pytest.mark.parametrize(
    "name",
    [
        'region"; DROP TABLE dataset; --',
        "region' OR '1'='1",
        "region/*comment*/",
        "region--",
    ],
)
def test_unlisted_hostile_column_names_are_rejected(
    sales: pd.DataFrame, name: str
) -> None:
    with pytest.raises(InvalidAnalysisPlanError, match="does not exist"):
        _run(sales, operation="sum", column=name)


def test_listed_hostile_column_name_is_quoted_not_executed() -> None:
    name = 'x"; DROP TABLE dataset; --'
    frame = pd.DataFrame(
        {
            name: pd.Series([1.0, 2.0], dtype="float64"),
            "keep": pd.Series(["a", "b"], dtype="string"),
        }
    )
    plan = AnalysisPlan(operation="sum", column=name)
    compiled = compile_plan(plan, describe_columns(frame))

    assert '"x""; DROP TABLE dataset; --"' in compiled.sql
    assert _is_safe_statement(compiled.sql)

    result = _engine().execute(DATASET_ID, frame, plan)
    assert result.rows == [{f"sum_{name}": 3.0}]
    # The statement was read-only: the dataset itself is unchanged.
    assert list(frame.columns) == [name, "keep"]


# ==========================================================================
# 4. Engine: timeout lifecycle, timing, scans, concurrency
# ==========================================================================


def _analysis_threads() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "datapilot-analysis"]


def _long_running_job(engine: AnalysisEngine, frame: pd.DataFrame) -> _AnalysisJob:
    compiled = CompiledQuery(
        sql="SELECT COUNT(*) AS \"row_count\" FROM range(100000000000) AS t(i)",
        parameters=(),
        where_sql="",
        where_parameters=(),
        output_columns=("row_count",),
        columns_used=(),
        order_by=(),
    )
    prepared = prepare_frame(frame, describe_columns(frame))
    return _AnalysisJob(
        engine, prepared, compiled, AnalysisPlan(operation="count_rows"), len(frame)
    )


def test_timeout_stops_the_worker_and_releases_its_connection() -> None:
    engine = _engine(analysis_timeout_seconds=5.0)
    frame = pd.DataFrame({"value": [1, 2, 3]})
    job = _long_running_job(engine, frame)

    assert _analysis_threads() == []
    with pytest.raises(AnalysisTimeoutError):
        engine._drive(job, time.monotonic() + 0.05)

    # The worker must have terminated, and it — not the caller — closed the
    # connection before returning.
    assert job.connection_closed is True
    assert _analysis_threads() == []


def test_one_deadline_covers_every_internal_query() -> None:
    """Two sequential queries must not each receive a fresh full budget."""

    engine = _engine(analysis_timeout_seconds=5.0)

    class _TwoQueryJob:
        def __init__(self) -> None:
            self.stop = threading.Event()
            self.queries_started = 0
            self.interrupts = 0

        def run(self) -> None:
            for _ in range(2):
                self.queries_started += 1
                if self.stop.wait(0.3):
                    return

        def interrupt(self) -> None:
            self.interrupts += 1
            self.stop.set()

        def raise_if_failed(self) -> None:
            return None

    job = _TwoQueryJob()
    started = time.monotonic()

    with pytest.raises(AnalysisTimeoutError):
        engine._drive(job, started + 0.15)  # type: ignore[arg-type]

    elapsed = time.monotonic() - started
    # The first query consumed the whole budget; the second never started.
    assert job.queries_started == 1
    assert job.interrupts >= 1
    assert elapsed < 0.3


def test_deadline_already_expired_never_starts_a_worker() -> None:
    engine = _engine()
    frame = pd.DataFrame({"value": [1]})
    job = _long_running_job(engine, frame)

    with pytest.raises(AnalysisTimeoutError):
        engine._drive(job, time.monotonic() - 1.0)

    # No worker ran, so no connection was ever opened.
    assert job.connection_closed is False


def test_job_closes_its_connection_when_the_query_fails(sales: pd.DataFrame) -> None:
    engine = _engine()
    compiled = CompiledQuery(
        sql='SELECT "missing" AS "row_count" FROM dataset',
        parameters=(),
        where_sql="",
        where_parameters=(),
        output_columns=("row_count",),
        columns_used=(),
        order_by=(),
    )
    prepared = prepare_frame(sales, describe_columns(sales))
    job = _AnalysisJob(
        engine, prepared, compiled, AnalysisPlan(operation="count_rows"), len(sales)
    )

    job.run()

    assert job.connection_closed is True
    with pytest.raises(AnalysisExecutionError):
        job.raise_if_failed()


def test_job_marks_closed_even_when_the_connection_cannot_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine()

    def fail() -> None:
        raise AnalysisExecutionError("no connection")

    monkeypatch.setattr(engine, "_connect", fail)
    prepared = pd.DataFrame({"value": [1]})
    compiled = CompiledQuery(
        sql="SELECT 1",
        parameters=(),
        where_sql="",
        where_parameters=(),
        output_columns=("x",),
        columns_used=(),
        order_by=(),
    )
    job = _AnalysisJob(
        engine, prepared, compiled, AnalysisPlan(operation="count_rows"), 1
    )

    job.run()

    assert job.connection_closed is True


def test_interrupt_is_safe_without_a_connection() -> None:
    engine = _engine()
    prepared = pd.DataFrame({"value": [1]})
    compiled = CompiledQuery(
        sql="SELECT 1",
        parameters=(),
        where_sql="",
        where_parameters=(),
        output_columns=("x",),
        columns_used=(),
        order_by=(),
    )
    job = _AnalysisJob(
        engine, prepared, compiled, AnalysisPlan(operation="count_rows"), 1
    )

    job.interrupt()  # must not raise


def test_duration_covers_the_matching_row_count(
    sales: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = _AnalysisJob._matching_rows

    def slow(self, connection):
        time.sleep(0.25)
        return original(self, connection)

    monkeypatch.setattr(_AnalysisJob, "_matching_rows", slow)

    result = _run(
        sales,
        operation="sum",
        column="amount",
        filters=[{"column": "region", "operator": "eq", "value": "north"}],
    )

    assert result.execution.duration_ms >= 200.0


class _ExplodingConnection:
    def execute(self, *_args: object, **_kwargs: object) -> None:
        raise AssertionError("the count query must not run")


def test_no_count_scan_without_filters(sales: pd.DataFrame) -> None:
    engine = _engine()
    compiled = compile_plan(
        AnalysisPlan(operation="sum", column="amount"), describe_columns(sales)
    )
    job = _AnalysisJob(
        engine,
        prepare_frame(sales, describe_columns(sales)),
        compiled,
        AnalysisPlan(operation="sum", column="amount"),
        len(sales),
    )

    assert job._matching_rows(_ExplodingConnection()) == len(sales)  # type: ignore[arg-type]


def test_count_rows_reuses_the_primary_count(sales: pd.DataFrame) -> None:
    engine = _engine()
    plan = AnalysisPlan(
        operation="count_rows",
        filters=[{"column": "region", "operator": "eq", "value": "north"}],
    )
    compiled = compile_plan(plan, describe_columns(sales))
    job = _AnalysisJob(
        engine,
        prepare_frame(sales, describe_columns(sales)),
        compiled,
        plan,
        len(sales),
    )
    job._result = pd.DataFrame({"row_count": [2]})

    assert job._matching_rows(_ExplodingConnection()) == 2  # type: ignore[arg-type]


def test_concurrent_analyses_are_bounded(sales: pd.DataFrame) -> None:
    engine = _engine(max_concurrent_analyses=1)
    assert engine.max_concurrency == 1

    assert engine._slots.acquire(blocking=False)
    try:
        with pytest.raises(AnalysisCapacityError):
            engine.execute(
                DATASET_ID, sales, AnalysisPlan(operation="count_rows")
            )
    finally:
        engine._slots.release()

    result = engine.execute(DATASET_ID, sales, AnalysisPlan(operation="count_rows"))
    assert result.rows == [{"row_count": len(sales)}]


def test_slot_is_not_taken_when_validation_fails(sales: pd.DataFrame) -> None:
    engine = _engine(max_concurrent_analyses=1)

    with pytest.raises(InvalidAnalysisPlanError):
        engine.execute(DATASET_ID, sales, AnalysisPlan(operation="sum", column="nope"))

    # Validation happens before the slot is acquired.
    assert engine._slots.acquire(blocking=False)
    engine._slots.release()


def test_slot_is_released_when_execution_fails(
    sales: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine = _engine(max_concurrent_analyses=1)

    def boom(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("preparation failed")

    monkeypatch.setattr("datapilot.analysis.engine.prepare_frame", boom)

    with pytest.raises(RuntimeError):
        engine.execute(DATASET_ID, sales, AnalysisPlan(operation="count_rows"))

    assert engine._slots.acquire(blocking=False)
    engine._slots.release()


# ==========================================================================
# 5. Data normalization and JSON safety
# ==========================================================================


def test_non_finite_data_is_treated_as_missing() -> None:
    frame = pd.DataFrame(
        {"value": [1.0, math.nan, math.inf, -math.inf, 2.0]}
    )

    total = _run(frame, operation="sum", column="value")
    missing = _run(frame, operation="missing_values", column="value")

    assert total.rows == [{"sum_value": 3.0}]
    assert missing.rows[0]["missing_count"] == 3


def test_rows_are_json_safe(sales: pd.DataFrame) -> None:
    result = _run(
        sales,
        operation="group_by",
        group_by=["order_date"],
        aggregations=[{"function": "sum", "column": "amount"}],
    )

    payload = result.model_dump(mode="json")
    for row in payload["rows"]:
        for value in row.values():
            assert value is None or isinstance(value, (str, int, float, bool))


def test_prepare_frame_does_not_mutate_the_source(sales: pd.DataFrame) -> None:
    before = sales.copy(deep=True)
    prepare_frame(sales, describe_columns(sales))

    pd.testing.assert_frame_equal(sales, before)


# ==========================================================================
# 6. Result metadata invariants
# ==========================================================================


def _execution(**overrides: object) -> ExecutionMetadata:
    payload: dict[str, object] = {
        "duration_ms": 1.0,
        "sql": "SELECT 1",
        "parameter_count": 0,
        "row_limit": 100,
        "truncated": False,
    }
    payload.update(overrides)
    return ExecutionMetadata(**payload)  # type: ignore[arg-type]


def _result(**overrides: object) -> AnalysisResult:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "operation": "count_rows",
        "columns_used": [],
        "group_by": [],
        "date_grouping": None,
        "filters_applied": [AppliedFilter(column="a", operator="eq")],
        "source_row_count": 10,
        "matched_row_count": 5,
        "result_row_count": 1,
        "rows": [{"row_count": 5}],
        "execution": _execution(),
        "evidence": ["computed"],
        "limitations": [],
    }
    payload.update(overrides)
    return AnalysisResult(**payload)  # type: ignore[arg-type]


def test_valid_result_is_accepted() -> None:
    assert _result().result_row_count == 1


@pytest.mark.parametrize("duration", [-1.0, math.inf, math.nan])
def test_duration_must_be_finite_and_non_negative(duration: float) -> None:
    with pytest.raises(ValidationError):
        _execution(duration_ms=duration)


@pytest.mark.parametrize("limit", [0, -1, MAX_RESULT_ROWS + 1])
def test_row_limit_must_be_positive_and_bounded(limit: int) -> None:
    with pytest.raises(ValidationError):
        _execution(row_limit=limit)


def test_result_row_count_must_match_rows() -> None:
    with pytest.raises(ValidationError, match="result_row_count"):
        _result(result_row_count=2)


def test_matched_rows_cannot_exceed_source_rows() -> None:
    with pytest.raises(ValidationError, match="matched_row_count"):
        _result(matched_row_count=11)


def test_result_rows_cannot_exceed_row_limit() -> None:
    with pytest.raises(ValidationError, match="row_limit"):
        _result(result_row_count=2, rows=[{}, {}], execution=_execution(row_limit=1))


def test_truncated_result_must_return_exactly_the_limit() -> None:
    with pytest.raises(ValidationError, match="truncated"):
        _result(execution=_execution(truncated=True, row_limit=5))


def test_grouped_result_cannot_exceed_matched_rows() -> None:
    with pytest.raises(ValidationError, match="grouped"):
        _result(
            operation="group_by",
            matched_row_count=1,
            result_row_count=2,
            rows=[{"a": 1}, {"a": 2}],
        )


def test_non_json_safe_row_value_is_rejected() -> None:
    with pytest.raises(ValidationError, match="JSON-safe"):
        _result(rows=[{"value": math.inf}])


def test_extra_fields_are_still_rejected() -> None:
    with pytest.raises(ValidationError):
        _result(unexpected="x")
    with pytest.raises(ValidationError):
        _execution(parameters=[1])


# ==========================================================================
# 7. API integration
# ==========================================================================


def _client(tmp_path, **overrides: object) -> TestClient:
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )
    return TestClient(create_app(settings))


CSV = b"region,amount\nnorth,10.5\nsouth,5.0\n"


def _upload(client: TestClient) -> str:
    response = client.post("/datasets", files={"file": ("s.csv", CSV, "text/csv")})
    assert response.status_code == 201
    return response.json()["dataset_id"]


def test_api_response_never_exposes_bound_parameter_values(tmp_path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {"column": "region", "operator": "eq", "value": "north"}
                ],
            },
        )

        assert response.status_code == 200
        execution = response.json()["execution"]
        assert "parameters" not in execution
        assert execution["parameter_count"] == 1
        # No raw bound value may appear anywhere in the serialized response.
        assert "north" not in json.dumps(response.json())
        assert response.json()["filters_applied"] == [
            {"column": "region", "operator": "eq"}
        ]


SENTINEL = "PRIVATE_FILTER_SENTINEL_7f31"


def _upload_with_sentinel(client: TestClient) -> str:
    payload = f"region,amount\n{SENTINEL},10.5\nother,5.0\n".encode("utf-8")
    response = client.post(
        "/datasets", files={"file": ("s.csv", payload, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def test_sentinel_is_absent_from_the_complete_api_response(tmp_path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload_with_sentinel(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {"column": "region", "operator": "eq", "value": SENTINEL}
                ],
            },
        )

    assert response.status_code == 200
    # The filter was genuinely applied, not silently dropped.
    assert response.json()["rows"] == [{"row_count": 1}]
    assert response.json()["filters_applied"] == [
        {"column": "region", "operator": "eq"}
    ]
    # Neither the raw HTTP text nor any parsed field contains the sentinel.
    assert SENTINEL not in response.text
    assert SENTINEL not in json.dumps(response.json())


def test_sentinel_is_absent_from_serialized_analysis_result() -> None:
    frame = pd.DataFrame(
        {"region": pd.Series([SENTINEL, "other"], dtype="string")}
    )
    result = _run(
        frame,
        operation="count_rows",
        filters=[{"column": "region", "operator": "eq", "value": SENTINEL}],
    )

    assert result.rows == [{"row_count": 1}]
    assert result.filters_applied == [
        AppliedFilter(column="region", operator="eq")
    ]
    assert SENTINEL not in json.dumps(result.model_dump(mode="json"))
    assert SENTINEL not in str(result)


def test_applied_filter_schema_has_no_value_field() -> None:
    assert set(AppliedFilter.model_fields) == {"column", "operator"}
    with pytest.raises(ValidationError):
        AppliedFilter(column="region", operator="eq", value=SENTINEL)

    assert AppliedFilter(column="region", operator="eq").model_dump() == {
        "column": "region",
        "operator": "eq",
    }


def test_api_returns_503_when_analysis_capacity_is_exhausted(tmp_path) -> None:
    with _client(tmp_path, max_concurrent_analyses=1) as client:
        dataset_id = _upload(client)
        engine = client.app.state.analysis_engine
        assert engine._slots.acquire(blocking=False)
        try:
            response = client.post(
                f"/datasets/{dataset_id}/analysis",
                json={"operation": "count_rows"},
            )
        finally:
            engine._slots.release()

        assert response.status_code == 503
        assert response.json()["error"] == "analysis_capacity_reached"


def test_api_rejects_reversed_range_with_client_error(tmp_path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {"column": "amount", "operator": "between", "value": [10.0, 1.0]}
                ],
            },
        )

        assert response.status_code == 400
        assert response.json()["error"] == "invalid_analysis_plan"


def test_api_rejects_out_of_range_integer_during_request_validation(tmp_path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {
                        "column": "amount",
                        "operator": "eq",
                        "value": MAX_SAFE_FILTER_INTEGER + 1,
                    }
                ],
            },
        )

        # The boundary is enforced by the Filter model, so FastAPI rejects the
        # request as a validation error before the analysis route is entered.
        # The rejection is sanitized: only location and type are exposed.
        assert response.status_code == 422
        body = response.json()
        assert body["error"] == "request_validation_failed"
        assert any(
            issue["location"] == ["body", "filters", 0]
            and issue["type"] == "value_error"
            for issue in body["issues"]
        )


def test_api_supports_not_in(tmp_path) -> None:
    with _client(tmp_path) as client:
        dataset_id = _upload(client)

        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={
                "operation": "count_rows",
                "filters": [
                    {"column": "region", "operator": "not_in", "value": ["north"]}
                ],
            },
        )

        assert response.status_code == 200
        assert response.json()["rows"] == [{"row_count": 1}]
