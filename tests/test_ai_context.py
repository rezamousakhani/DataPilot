"""Privacy, determinism, and size behaviour of the AI planning context."""

from __future__ import annotations

import copy
import json
from types import SimpleNamespace

import pandas as pd
import pytest

from datapilot.ai.context import (
    build_dataset_context,
    context_size_bytes,
    serialize_context,
)
from datapilot.data.profiling import describe_columns, profile_dataset

ALLOWED_COLUMN_KEYS = {
    "name",
    "kind",
    "dtype",
    "missing_percentage",
    "distinct_count",
    "mean",
    "std",
}


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.Series(
                ["north", "south", "north", "east", "west"], dtype="string"
            ),
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "active": pd.Series([True, False, True, True, False], dtype="boolean"),
            "when": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-01-04",
                    "2024-01-05",
                ]
            ),
        }
    )


def _build(
    frame: pd.DataFrame | None = None,
    *,
    max_bytes: int = 1_000_000,
    min_rows: int = 5,
) -> dict[str, object]:
    current = frame if frame is not None else _frame()
    return build_dataset_context(
        profile_dataset(current),
        describe_columns(current),
        max_bytes=max_bytes,
        min_rows_for_numeric_stats=min_rows,
    )


def _column(context: dict[str, object], name: str) -> dict[str, object]:
    for column in context["columns"]:  # type: ignore[union-attr]
        if column["name"] == name:
            return column
    raise AssertionError(f"column {name} missing from context")


# ---------------------------------------------------------------------------
# Allowlist and privacy
# ---------------------------------------------------------------------------


def test_only_allowlisted_keys_are_emitted() -> None:
    context = _build()

    assert set(context) == {
        "dataset",
        "columns",
        "statistics_truncated",
        "columns_truncated",
    }
    assert set(context["dataset"]) == {"row_count", "column_count"}  # type: ignore[arg-type]
    for column in context["columns"]:  # type: ignore[union-attr]
        assert set(column) <= ALLOWED_COLUMN_KEYS


def test_numeric_column_has_allowlisted_statistics() -> None:
    context = _build()
    amount = _column(context, "amount")

    assert amount["kind"] == "numeric"
    assert amount["dtype"] == "float64"
    assert amount["mean"] == 30.0
    assert amount["std"] == 15.81
    assert "distinct_count" not in amount


def test_string_and_boolean_columns_keep_distinct_counts_only() -> None:
    context = _build()

    for name, kind in (("region", "string"), ("active", "boolean")):
        column = _column(context, name)
        assert column["kind"] == kind
        assert "distinct_count" in column
        assert "mean" not in column
        assert "std" not in column


def test_datetime_column_has_no_optional_statistics() -> None:
    when = _column(_build(), "when")

    assert when["kind"] == "datetime"
    assert set(when) == {"name", "kind", "dtype", "missing_percentage"}


def test_raw_cell_values_and_frequent_values_never_appear() -> None:
    sentinel = "PRIVATE_CELL_SENTINEL_7f31"
    frame = pd.DataFrame(
        {"secret": pd.Series([sentinel, sentinel, "other"], dtype="string")}
    )

    text = serialize_context(_build(frame))

    assert sentinel not in text
    assert "most_frequent_values" not in text


def test_unknown_source_fields_are_ignored() -> None:
    frame = _frame()
    profile = profile_dataset(frame)
    profile["dataset_id"] = "0" * 32
    profile["filename"] = "private-file.csv"
    profile["correlation_matrix"] = {"amount": {"amount": 1.0}}
    profile["columns"][0]["raw_sample"] = ["PRIVATE_SAMPLE"]
    profile["columns"][0]["outlier_summary"] = {"count": 1}

    text = serialize_context(
        build_dataset_context(
            profile,
            describe_columns(frame),
            max_bytes=1_000_000,
            min_rows_for_numeric_stats=5,
        )
    )

    for forbidden in (
        "dataset_id",
        "private-file.csv",
        "correlation_matrix",
        "raw_sample",
        "PRIVATE_SAMPLE",
        "outlier_summary",
        "most_frequent_values",
    ):
        assert forbidden not in text


def test_control_characters_in_column_names_are_rejected() -> None:
    frame = pd.DataFrame(
        {"bad\x00name": pd.Series(["a", "b"], dtype="string")}
    )

    with pytest.raises(ValueError) as excinfo:
        _build(frame)

    assert "bad" not in str(excinfo.value)


def test_overlong_column_names_are_rejected() -> None:
    frame = pd.DataFrame(
        {("x" * 129): pd.Series(["a", "b"], dtype="string")}
    )

    with pytest.raises(ValueError):
        _build(frame)


def test_column_names_at_the_limit_are_accepted() -> None:
    name = "x" * 128
    frame = pd.DataFrame({name: pd.Series(["a", "b"], dtype="string")})

    assert _column(_build(frame), name)["name"] == name


def test_duplicate_supplied_columns_are_rejected() -> None:
    frame = _frame()
    columns = describe_columns(frame)
    duplicated = (columns[0], columns[0], *columns[2:])

    with pytest.raises(ValueError, match="ambiguous") as excinfo:
        build_dataset_context(
            profile_dataset(frame),
            duplicated,
            max_bytes=1_000_000,
            min_rows_for_numeric_stats=5,
        )

    assert "region" not in str(excinfo.value)
    assert "amount" not in str(excinfo.value)


def test_duplicate_replacing_a_profile_column_is_rejected() -> None:
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, 3.0],
            "region": pd.Series(["a", "b", "c"], dtype="string"),
        }
    )
    columns = describe_columns(frame)
    amount = next(column for column in columns if column.name == "amount")

    with pytest.raises(ValueError, match="ambiguous"):
        build_dataset_context(
            profile_dataset(frame),
            (amount, amount),
            max_bytes=1_000_000,
            min_rows_for_numeric_stats=5,
        )


def test_matching_metadata_is_accepted_in_supplied_order() -> None:
    context = _build()

    assert [column["name"] for column in context["columns"]] == [
        "region",
        "amount",
        "active",
        "when",
    ]


@pytest.mark.parametrize(
    "kind",
    [["numeric"], {"numeric": True}, {"numeric"}, None, 3],
)
def test_malformed_unhashable_kind_is_rejected_safely(kind: object) -> None:
    frame = pd.DataFrame({"amount": [1.0, 2.0, 3.0]})
    malformed = SimpleNamespace(name="amount", kind=kind, dtype="float64")

    with pytest.raises(ValueError, match="kind is invalid") as excinfo:
        build_dataset_context(
            profile_dataset(frame),
            [malformed],
            max_bytes=1_000_000,
            min_rows_for_numeric_stats=5,
        )

    assert "amount" not in str(excinfo.value)


def test_source_profile_and_columns_are_not_mutated() -> None:
    frame = _frame()
    profile = profile_dataset(frame)
    columns = describe_columns(frame)
    before = copy.deepcopy(profile)

    build_dataset_context(
        profile,
        columns,
        max_bytes=1_000_000,
        min_rows_for_numeric_stats=5,
    )

    assert profile == before
    assert columns == describe_columns(frame)


# ---------------------------------------------------------------------------
# Numeric statistics
# ---------------------------------------------------------------------------


def test_numeric_statistics_are_omitted_below_the_row_threshold() -> None:
    amount = _column(_build(min_rows=6), "amount")

    assert "mean" not in amount
    assert "std" not in amount


def test_numeric_statistics_are_never_added_to_other_kinds() -> None:
    frame = _frame()
    profile = profile_dataset(frame)
    for column in profile["columns"]:
        if column["name"] != "amount":
            column["numeric_statistics"] = {
                "mean": 1.0,
                "standard_deviation": 2.0,
            }

    context = build_dataset_context(
        profile,
        describe_columns(frame),
        max_bytes=1_000_000,
        min_rows_for_numeric_stats=5,
    )

    for name in ("region", "active", "when"):
        assert "mean" not in _column(context, name)
        assert "std" not in _column(context, name)


def test_non_finite_statistics_are_omitted() -> None:
    frame = _frame()
    profile = profile_dataset(frame)
    amount = next(c for c in profile["columns"] if c["name"] == "amount")
    amount["numeric_statistics"]["mean"] = float("nan")
    amount["numeric_statistics"]["standard_deviation"] = float("inf")

    context = build_dataset_context(
        profile,
        describe_columns(frame),
        max_bytes=1_000_000,
        min_rows_for_numeric_stats=5,
    )
    column = _column(context, "amount")

    assert "mean" not in column
    assert "std" not in column


def test_missing_optional_statistics_are_omitted() -> None:
    frame = _frame()
    profile = profile_dataset(frame)
    for column in profile["columns"]:
        column["numeric_statistics"] = None
        column["categorical_statistics"] = None

    context = build_dataset_context(
        profile,
        describe_columns(frame),
        max_bytes=1_000_000,
        min_rows_for_numeric_stats=5,
    )

    for column in context["columns"]:
        assert set(column) == {
            "name",
            "kind",
            "dtype",
            "missing_percentage",
        }


def test_boolean_values_are_not_treated_as_numeric_statistics() -> None:
    frame = _frame()
    profile = profile_dataset(frame)
    amount = next(c for c in profile["columns"] if c["name"] == "amount")
    amount["numeric_statistics"]["mean"] = True
    amount["numeric_statistics"]["standard_deviation"] = False

    column = _column(
        build_dataset_context(
            profile,
            describe_columns(frame),
            max_bytes=1_000_000,
            min_rows_for_numeric_stats=5,
        ),
        "amount",
    )

    assert "mean" not in column
    assert "std" not in column


# ---------------------------------------------------------------------------
# Determinism and serialization
# ---------------------------------------------------------------------------


def test_repeated_calls_produce_identical_output() -> None:
    first = _build()
    second = _build()

    assert first == second
    assert serialize_context(first) == serialize_context(second)


def test_output_is_valid_json() -> None:
    assert isinstance(json.loads(serialize_context(_build())), dict)


def test_byte_size_matches_utf8_encoding() -> None:
    context = _build()

    assert context_size_bytes(context) == len(
        serialize_context(context).encode("utf-8")
    )


def test_unicode_column_names_are_preserved() -> None:
    name = "région_日本"
    frame = pd.DataFrame({name: pd.Series(["a", "b"], dtype="string")})

    context = _build(frame)

    assert _column(context, name)["name"] == name
    assert name in serialize_context(context)
    assert context_size_bytes(context) > len(serialize_context(context))


# ---------------------------------------------------------------------------
# Size degradation
# ---------------------------------------------------------------------------


def _degradation_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "amount": [10.0, 20.0, 30.0, 40.0, 50.0],
            "region": pd.Series(["north"] * 5, dtype="string"),
            "note": pd.Series(["alpha"] * 5, dtype="string"),
        }
    )


def _sizes() -> tuple[int, int, int]:
    frame = _degradation_frame()
    full = _build(frame)
    no_stats = copy.deepcopy(full)
    for column in no_stats["columns"]:
        column.pop("mean", None)
        column.pop("std", None)
    no_stats["statistics_truncated"] = True
    no_distinct = copy.deepcopy(no_stats)
    for column in no_distinct["columns"]:
        column.pop("distinct_count", None)

    return (
        context_size_bytes(full),
        context_size_bytes(no_stats),
        context_size_bytes(no_distinct),
    )


def test_statistics_are_removed_before_distinct_counts() -> None:
    _, no_stats_size, _ = _sizes()
    frame = _degradation_frame()

    context = _build(frame, max_bytes=no_stats_size)

    assert context["statistics_truncated"] is True
    assert context["columns_truncated"] is False
    assert len(context["columns"]) == 3
    for column in context["columns"]:
        assert "mean" not in column
        assert "std" not in column
    assert "distinct_count" in _column(context, "region")


def test_distinct_counts_are_removed_second() -> None:
    _, _, no_distinct_size = _sizes()
    frame = _degradation_frame()

    context = _build(frame, max_bytes=no_distinct_size)

    assert context["statistics_truncated"] is True
    assert context["columns_truncated"] is False
    assert len(context["columns"]) == 3
    for column in context["columns"]:
        assert "distinct_count" not in column


def test_columns_are_truncated_last_and_order_is_preserved() -> None:
    _, _, no_distinct_size = _sizes()
    frame = _degradation_frame()

    context = _build(frame, max_bytes=no_distinct_size - 1)

    assert context["columns_truncated"] is True
    assert context["statistics_truncated"] is True
    names = [column["name"] for column in context["columns"]]
    assert names == ["amount", "region"][: len(names)]
    assert len(names) < 3
    assert context["dataset"]["column_count"] == 3


@pytest.mark.parametrize("cap", [1, 2, 50])
def test_minimal_metadata_exceeding_the_cap_raises(cap: int) -> None:
    with pytest.raises(ValueError, match="cannot fit"):
        _build(_degradation_frame(), max_bytes=cap)


@pytest.mark.parametrize("cap_offset", [0, -1, -20, -60])
def test_returned_context_never_exceeds_the_cap(cap_offset: int) -> None:
    _, _, no_distinct_size = _sizes()
    cap = no_distinct_size + cap_offset
    if cap <= 0:
        pytest.skip("cap would be non-positive")

    context = _build(_degradation_frame(), max_bytes=cap)

    assert context_size_bytes(context) <= cap


@pytest.mark.parametrize("max_bytes", [0, -1, True, 1.5])
def test_invalid_max_bytes_is_rejected(max_bytes: object) -> None:
    frame = _degradation_frame()

    with pytest.raises(ValueError):
        build_dataset_context(
            profile_dataset(frame),
            describe_columns(frame),
            max_bytes=max_bytes,  # type: ignore[arg-type]
            min_rows_for_numeric_stats=5,
        )


@pytest.mark.parametrize("min_rows", [0, -1, True])
def test_invalid_min_rows_is_rejected(min_rows: object) -> None:
    frame = _degradation_frame()

    with pytest.raises(ValueError):
        build_dataset_context(
            profile_dataset(frame),
            describe_columns(frame),
            max_bytes=1_000_000,
            min_rows_for_numeric_stats=min_rows,  # type: ignore[arg-type]
        )
