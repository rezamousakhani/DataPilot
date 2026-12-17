"""Deterministic automatic insights engine: categories, evidence, and bounds."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from datapilot.insights import build_dataset_insights

DATASET_ID = "a" * 32


def _by_kind(response):
    result: dict[str, list] = {}
    for insight in response.insights:
        result.setdefault(insight.kind, []).append(insight)
    return result


def _evidence(insight) -> dict[str, object]:
    return {item.metric: item.value for item in insight.evidence}


def test_data_quality_insights_report_missing_duplicates_constant_and_cardinality() -> None:
    frame = pd.DataFrame(
        {
            "id": [f"ID-{index}" for index in range(20)],
            "empty": [None] * 20,
            "mostly_missing": [None] * 15 + [1.0] * 5,
            "constant": ["same"] * 20,
            "near_constant": ["common"] * 19 + ["rare"],
            "group": ["a"] * 10 + ["b"] * 10,
        }
    )
    # Two exact duplicate rows (copies of rows 15 and 16, which have values).
    frame = pd.concat([frame, frame.iloc[[15, 16]]], ignore_index=True)

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert response.dataset_id == DATASET_ID
    assert response.row_count == 22
    assert "duplicate_rows" in kinds
    assert _evidence(kinds["duplicate_rows"][0])["duplicate_rows"] == 2
    assert "fully_missing_column" in kinds
    missing = kinds["fully_missing_column"][0]
    assert missing.columns == ["empty"]
    assert _evidence(missing)["missing_count"] == 22
    assert "missing_concentration" in kinds
    mostly = next(
        item for item in kinds["missing_concentration"] if item.columns == ["mostly_missing"]
    )
    assert _evidence(mostly)["missing_count"] == 15
    assert _evidence(mostly)["missing_percentage"] == pytest.approx(15 / 22 * 100, abs=0.1)
    assert "constant_column" in kinds
    assert any(item.columns == ["constant"] for item in kinds["constant_column"])
    assert "near_constant_column" in kinds
    assert any(item.columns == ["near_constant"] for item in kinds["near_constant_column"])
    assert "high_cardinality_column" in kinds
    assert kinds["high_cardinality_column"][0].columns == ["id"]
    assert all(item.id.startswith("ins-") for item in response.insights)
    assert len({item.id for item in response.insights}) == len(response.insights)


def test_format_inconsistency_detects_mixed_numeric_and_text_values() -> None:
    frame = pd.DataFrame(
        {
            "mixed": ["1", "2", "3", "4", "not-a-number", "missing?"] * 3,
            "clean": ["x", "y"] * 9,
        }
    )

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "format_inconsistency" in kinds
    insight = kinds["format_inconsistency"][0]
    assert insight.columns == ["mixed"]
    evidence = _evidence(insight)
    assert 20.0 <= float(evidence["numeric_like_percentage"]) < 80.0
    assert evidence["sample_size"] >= 5


def test_numeric_skewness_outliers_and_value_concentration_are_evidence_backed() -> None:
    values = [float(value) for value in range(1, 20)] + [1000.0]
    frame = pd.DataFrame({"amount": values})

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "numeric_skewness" in kinds
    skew = kinds["numeric_skewness"][0]
    assert _evidence(skew)["skewness"] == pytest.approx(float(pd.Series(values).skew()), rel=1e-2)
    assert _evidence(skew)["non_null_count"] == 20

    assert "outliers" in kinds
    outliers = kinds["outliers"][0]
    assert _evidence(outliers)["outlier_count"] >= 1
    assert "valid extreme" in outliers.description
    assert "IQR" in outliers.detection_method

    assert "value_concentration" in kinds
    concentration = kinds["value_concentration"][0]
    assert _evidence(concentration)["top_decile_share_percentage"] > 50.0
    assert concentration.sample_size == 20


def test_zero_iqr_extreme_values_use_a_bounded_fallback_screen() -> None:
    values = [1.0] * 18 + [2.0, 1000.0]
    response = build_dataset_insights(
        pd.DataFrame({"amount": values}), dataset_id=DATASET_ID
    )
    kinds = _by_kind(response)
    assert "outliers" in kinds
    assert "standard deviation" in kinds["outliers"][0].detection_method.lower()
    assert _evidence(kinds["outliers"][0])["outlier_count"] >= 1


def test_constant_numeric_column_does_not_produce_skew_or_outliers() -> None:
    frame = pd.DataFrame({"amount": [5.0] * 12})

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "constant_column" in kinds
    assert "numeric_skewness" not in kinds
    assert "outliers" not in kinds
    assert "value_concentration" not in kinds


def test_strong_correlation_is_bounded_and_descriptive() -> None:
    frame = pd.DataFrame(
        {
            "x": list(range(1, 31)),
            "y": [value * 2.0 for value in range(1, 31)],
            "noise": [((index * 7) % 11) - 5 for index in range(30)],
        }
    )

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "strong_correlation" in kinds
    correlation = kinds["strong_correlation"][0]
    assert correlation.columns == ["x", "y"]
    evidence = _evidence(correlation)
    assert evidence["pearson_correlation"] == pytest.approx(1.0)
    assert evidence["pairwise_rows"] == 30
    assert "not evidence of causation" in correlation.description
    assert "Pearson" in correlation.detection_method


def test_correlation_columns_are_bounded_before_computation() -> None:
    base = list(range(1, 21))
    frame = pd.DataFrame(
        {
            "a": base,
            "b": [value * 2 for value in base],
            "c": [value * 3 for value in base],
            "d": [value * 4 for value in base],
        }
    )

    response = build_dataset_insights(
        frame,
        dataset_id=DATASET_ID,
        max_correlation_columns=2,
    )
    kinds = _by_kind(response)

    assert response.limits.max_correlation_columns == 2
    assert any("first 2 numeric columns" in item for item in response.limitations)
    for insight in kinds.get("strong_correlation", []):
        assert set(insight.columns) <= {"a", "b"}


def test_group_insights_cover_top_performers_and_group_differences() -> None:
    frame = pd.DataFrame(
        {
            "region": ["north"] * 6 + ["south"] * 6 + ["east"] * 6,
            "revenue": [10, 11, 12, 13, 14, 15] + [20, 21, 22, 23, 24, 25] + [5, 6, 7, 8, 9, 10],
            "margin": [-10, -9, -8, -7, -6, -5] + [10, 11, 12, 13, 14, 15] + [0, 1, 2, 3, 4, 5],
        }
    )

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "top_performers" in kinds
    top = kinds["top_performers"][0]
    assert "revenue" in top.columns
    assert _evidence(top)["top_group"] == "south"
    assert _evidence(top)["bottom_group"] == "east"

    assert "group_difference" in kinds
    difference = kinds["group_difference"][0]
    assert "margin" in difference.columns
    assert "not a significance test" in difference.confidence_note.lower()
    assert _evidence(difference)["highest_group"] == "south"
    assert _evidence(difference)["lowest_group"] == "north"


def test_dominant_category_is_reported_for_string_categories() -> None:
    frame = pd.DataFrame(
        {
            "channel": ["Online"] * 14 + ["Store"] * 4 + ["Partner"] * 2,
        }
    )

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "dominant_category" in kinds
    insight = kinds["dominant_category"][0]
    assert insight.columns == ["channel"]
    evidence = _evidence(insight)
    assert evidence["dominant_value"] == "Online"
    assert evidence["dominant_share_percentage"] == pytest.approx(70.0)


def test_time_trend_requires_a_datetime_column_and_enough_periods() -> None:
    dates = pd.to_datetime(
        ["2024-01-05", "2024-01-20", "2024-02-10", "2024-02-20", "2024-03-05", "2024-03-20"]
    )
    frame = pd.DataFrame({"order_date": dates, "sales": [10, 12, 20, 22, 35, 38]})

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "time_trend" in kinds
    trend = kinds["time_trend"][0]
    assert set(trend.columns) == {"order_date", "sales"}
    evidence = _evidence(trend)
    assert evidence["period_count"] == 3
    assert evidence["first_period"] == "2024-01"
    assert evidence["last_period"] == "2024-03"
    assert evidence["first_value"] == pytest.approx(11.0)
    assert evidence["last_value"] == pytest.approx(36.5)
    assert "no forecast" in trend.detection_method.lower()

    without_dates = build_dataset_insights(
        pd.DataFrame({"sales": [10, 20, 30, 40, 50]}),
        dataset_id=DATASET_ID,
    )
    assert any("No valid datetime column" in item for item in without_dates.limitations)
    assert "time_trend" not in _by_kind(without_dates)


def test_time_trend_is_not_reported_with_too_few_periods() -> None:
    frame = pd.DataFrame(
        {
            "when": pd.to_datetime(
                ["2024-01-01", "2024-01-01", "2024-01-02", "2024-01-02", "2024-01-02"]
            ),
            "value": [1, 2, 3, 4, 5],
        }
    )
    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)
    assert "time_trend" not in kinds
    assert any("not reported" in item for item in response.limitations)


def test_empty_small_and_mixed_datasets_are_safe() -> None:
    empty = build_dataset_insights(pd.DataFrame({"a": []}), dataset_id=DATASET_ID)
    assert empty.insights == []
    assert empty.row_count == 0
    assert empty.limitations

    small = build_dataset_insights(
        pd.DataFrame({"a": [1, 2], "b": ["x", "y"]}), dataset_id=DATASET_ID
    )
    assert small.insights == []
    assert any("fewer than 5 rows" in item for item in small.limitations)

    mixed = build_dataset_insights(
        pd.DataFrame({"mixed": [1, "two", None, 3.5, "four", 5]}),
        dataset_id=DATASET_ID,
    )
    assert isinstance(mixed.insights, list)
    assert mixed.row_count == 6


def test_output_and_column_bounds_are_enforced() -> None:
    columns: dict[str, object] = {}
    for index in range(8):
        columns[f"num_{index}"] = [float(row + index) for row in range(10)]
        columns[f"cat_{index}"] = ["a"] * 8 + ["b"] * 2
    frame = pd.DataFrame(columns)

    response = build_dataset_insights(
        frame,
        dataset_id=DATASET_ID,
        max_insights=3,
        max_columns=4,
        max_correlation_columns=3,
    )

    assert len(response.insights) <= 3
    assert response.limits.max_insights == 3
    assert response.limits.max_columns_scanned == 4
    assert response.limits.max_correlation_columns == 3
    assert response.limits.insights_truncated is True
    assert response.limits.columns_truncated is True
    assert any("limited to the first 4 columns" in item for item in response.limitations)
    assert any("top 3 insights" in item for item in response.limitations)
    # Every insight must reference only columns that were actually scanned.
    scanned = {f"num_{index}" for index in range(4)} | {f"cat_{index}" for index in range(4)}
    for insight in response.insights:
        assert set(insight.columns) <= scanned


def test_insight_ids_and_ordering_are_deterministic() -> None:
    frame = pd.DataFrame(
        {
            "region": ["north", "south"] * 10,
            "amount": [10.0, 20.0] * 10,
        }
    )
    first = build_dataset_insights(frame, dataset_id=DATASET_ID)
    second = build_dataset_insights(frame, dataset_id=DATASET_ID)

    assert [item.id for item in first.insights] == [item.id for item in second.insights]
    assert [item.title for item in first.insights] == [item.title for item in second.insights]
    severities = [item.severity for item in first.insights]
    rank = {"high": 0, "medium": 1, "low": 2}
    assert severities == sorted(severities, key=lambda value: rank[value])


def test_no_nan_or_infinite_values_escape_in_evidence() -> None:
    frame = pd.DataFrame(
        {
            "amount": [1.0, 2.0, float("nan"), float("inf"), 10.0, 20.0, 30.0],
        }
    )
    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    for insight in response.insights:
        for item in insight.evidence:
            if isinstance(item.value, float):
                assert math.isfinite(item.value)


def test_time_trend_handles_missing_and_non_finite_metric_values() -> None:
    frame = pd.DataFrame(
        {
            "when": pd.to_datetime(
                [
                    "2024-01-01",
                    "2024-01-02",
                    "2024-01-03",
                    "2024-02-01",
                    "2024-02-02",
                    "2024-03-01",
                    "2024-03-02",
                ]
            ),
            "value": [1.0, None, 3.0, 4.0, float("inf"), 6.0, 6.0],
        }
    )

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "time_trend" in kinds
    trend = kinds["time_trend"][0]
    evidence = _evidence(trend)
    assert evidence["first_value"] == pytest.approx(2.0)
    assert evidence["last_value"] == pytest.approx(6.0)
    assert evidence["period_count"] == 3
    assert evidence["first_period"] == "2024-01"
    assert evidence["last_period"] == "2024-03"


def test_negative_metrics_do_not_produce_misleading_concentration_or_top_performers() -> None:
    frame = pd.DataFrame(
        {
            "region": ["a"] * 5 + ["b"] * 5,
            "amount": [100, 100, 100, 100, 100, 10, 10, 10, 10, -50],
        }
    )

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "top_performers" not in kinds
    assert "value_concentration" not in kinds


def test_balanced_categories_are_not_reported_as_dominant() -> None:
    frame = pd.DataFrame({"region": ["a"] * 5 + ["b"] * 5})

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "dominant_category" not in kinds


def test_small_datasets_use_low_confidence_for_quality_findings() -> None:
    frame = pd.DataFrame({"a": [None, 1], "b": ["same", "same"]})

    response = build_dataset_insights(frame, dataset_id=DATASET_ID)
    kinds = _by_kind(response)

    assert "missing_concentration" in kinds
    assert kinds["missing_concentration"][0].severity == "low"
    assert kinds["missing_concentration"][0].confidence == "low"
    assert "constant_column" in kinds
    assert kinds["constant_column"][0].confidence == "low"
