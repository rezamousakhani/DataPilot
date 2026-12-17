"""Deterministic automatic insight discovery.

The engine scans a dataset snapshot with bounded Pandas/NumPy calculations and
returns structured, evidence-backed findings. It never mutates the frame, never
executes generated code or SQL, and never calls a model. Every returned number
is computed here from the actual data.

Bounds are deliberate: at most ``max_columns`` columns are scanned for
per-column and group findings, at most ``max_correlation_columns`` numeric
columns are passed to correlation, and the final list is capped by
``max_insights`` after deterministic ordering.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from datapilot.data.ingestion import json_safe_value
from datapilot.data.profiling import ColumnInfo, describe_columns
from datapilot.schemas.insights import (
    DatasetInsightsResponse,
    Insight,
    InsightCategory,
    InsightConfidence,
    InsightEvidence,
    InsightKind,
    InsightLimits,
    InsightSeverity,
)

DEFAULT_MAX_INSIGHTS = 20
DEFAULT_MAX_COLUMNS = 50
DEFAULT_MAX_CORRELATION_COLUMNS = 15

MIN_ROWS_FOR_STATS = 5
MIN_GROUP_SIZE = 3
MAX_EVIDENCE = 8
SAMPLE_FOR_FORMAT = 1_000

_CORRELATION_THRESHOLD = 0.7
_SKEW_THRESHOLD = 1.0
_MISSING_PERCENT_THRESHOLD = 10.0
_DOMINANT_SHARE_THRESHOLD = 0.6
_NEAR_CONSTANT_SHARE_THRESHOLD = 0.95
_HIGH_CARDINALITY_THRESHOLD = 20
_TOP_DECILE_SHARE_THRESHOLD = 0.5

_KIND_CAPS: dict[str, int] = {
    "fully_missing_column": 5,
    "missing_concentration": 5,
    "duplicate_rows": 1,
    "constant_column": 4,
    "near_constant_column": 3,
    "high_cardinality_column": 3,
    "format_inconsistency": 3,
    "numeric_skewness": 4,
    "outliers": 4,
    "dominant_category": 4,
    "strong_correlation": 3,
    "time_trend": 2,
    "top_performers": 3,
    "group_difference": 3,
    "value_concentration": 3,
}

_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
_CATEGORY_RANK = {
    "data_quality": 0,
    "statistical_pattern": 1,
    "business_insight": 2,
}
_VALUE_METRIC_PRIMARY = re.compile(
    r"amount|revenue|sales|value|total|profit|income", re.IGNORECASE
)
_VALUE_METRIC_SECONDARY = re.compile(
    r"price|cost|spend|score|hours|minutes|count|units|quantity", re.IGNORECASE
)


def _preferred_numeric_columns(names: Sequence[str]) -> list[str]:
    """Order numeric candidates so value-like columns lead group/trend checks."""

    def rank(name: str) -> tuple[int, int]:
        if _VALUE_METRIC_PRIMARY.search(name):
            tier = 0
        elif _VALUE_METRIC_SECONDARY.search(name):
            tier = 1
        else:
            tier = 2
        return tier, list(names).index(name)

    return sorted(names, key=rank)


def _shorten(text: str, limit: int) -> str:
    text = str(text).strip() or "—"
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def _round(value: Any, digits: int = 4) -> float | None:
    if isinstance(value, bool):
        return None
    if not isinstance(value, (int, float, np.integer, np.floating)):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return round(number, digits)


def _display(value: Any, limit: int = 80) -> str:
    safe = json_safe_value(value)
    if isinstance(safe, float):
        text = f"{safe:g}" if math.isfinite(safe) else "—"
    elif safe is None:
        text = "—"
    else:
        text = str(safe)
    return _shorten(text, limit)


def _insight_id(kind: str, columns: Sequence[str], discriminator: str) -> str:
    key = f"{kind}|{'|'.join(columns)}|{discriminator}"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:12]
    return f"ins-{digest}"


def _make_insight(
    *,
    category: InsightCategory,
    kind: InsightKind,
    title: str,
    description: str,
    severity: InsightSeverity,
    confidence: InsightConfidence,
    confidence_note: str,
    columns: Sequence[str],
    evidence: Sequence[tuple[str, Any, str | None]],
    sample_size: int,
    scope: str,
    detection_method: str,
    suggested_action: str,
    discriminator: str = "",
) -> Insight:
    column_list = [_shorten(str(column), 128) for column in columns][:10]
    evidence_items: list[InsightEvidence] = []
    for metric, value, unit in list(evidence)[:MAX_EVIDENCE]:
        if isinstance(value, bool):
            prepared: int | float | str | None = str(value).lower()
        elif isinstance(value, (int, float, np.integer, np.floating)):
            prepared = _round(value)
        elif isinstance(value, str):
            prepared = _shorten(value, 200)
        else:
            prepared = None
        evidence_items.append(
            InsightEvidence(
                metric=_shorten(metric, 80),
                value=prepared,
                unit=_shorten(unit, 24) if unit else None,
            )
        )
    return Insight(
        id=_insight_id(kind, column_list, discriminator),
        category=category,
        kind=kind,
        title=_shorten(title, 160),
        description=_shorten(description, 600),
        severity=severity,
        confidence=confidence,
        confidence_note=_shorten(confidence_note, 240),
        columns=column_list,
        evidence=evidence_items,
        sample_size=max(0, int(sample_size)),
        scope=_shorten(scope, 240),
        detection_method=_shorten(detection_method, 240),
        suggested_action=_shorten(suggested_action, 300),
    )


def _sorted_counts(series: pd.Series) -> list[tuple[Any, int]]:
    try:
        counts = series.value_counts(dropna=True, sort=False)
    except Exception:
        return []
    items = [(json_safe_value(value), int(count)) for value, count in counts.items()]
    items.sort(key=lambda item: (-item[1], type(item[0]).__name__, repr(item[0])))
    return items


def _numeric_series(series: pd.Series) -> pd.Series:
    try:
        values = pd.to_numeric(series, errors="coerce").astype(float)
    except Exception:
        return pd.Series([], dtype=float)
    array = values.to_numpy(dtype=float)
    return pd.Series(array[np.isfinite(array)], index=values.index[np.isfinite(array)])


def _aligned_numeric(series: pd.Series) -> pd.Series:
    """Numeric values aligned to the original index, with non-finite as NaN."""

    try:
        values = pd.to_numeric(series, errors="coerce").astype(float)
    except Exception:
        return pd.Series([float("nan")] * len(series), index=series.index, dtype=float)
    return values.replace([np.inf, -np.inf], np.nan)


def _format_inconsistency(series: pd.Series) -> tuple[float, float, int] | None:
    values = series.dropna().astype("string")
    if len(values) < 5:
        return None
    sample = values.head(SAMPLE_FOR_FORMAT)
    try:
        date_ratio = float(
            pd.to_datetime(sample, errors="coerce", format="mixed").notna().mean()
        )
    except Exception:
        date_ratio = 0.0
    try:
        numeric_ratio = float(pd.to_numeric(sample, errors="coerce").notna().mean())
    except Exception:
        numeric_ratio = 0.0
    if 0.2 <= date_ratio < 0.8 and date_ratio >= numeric_ratio:
        return date_ratio, numeric_ratio, len(sample)
    if 0.2 <= numeric_ratio < 0.8:
        return date_ratio, numeric_ratio, len(sample)
    return None


def build_dataset_insights(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    max_insights: int = DEFAULT_MAX_INSIGHTS,
    max_columns: int = DEFAULT_MAX_COLUMNS,
    max_correlation_columns: int = DEFAULT_MAX_CORRELATION_COLUMNS,
) -> DatasetInsightsResponse:
    """Discover bounded deterministic insights for one dataset snapshot."""

    max_insights = int(max_insights)
    max_columns = int(max_columns)
    max_correlation_columns = int(max_correlation_columns)
    if max_insights < 1:
        raise ValueError("max_insights must be positive")
    if max_columns < 1:
        raise ValueError("max_columns must be positive")
    if max_correlation_columns < 2:
        raise ValueError("max_correlation_columns must be at least 2")

    row_count = int(len(frame.index))
    column_count = int(frame.shape[1])
    small_sample = row_count < MIN_ROWS_FOR_STATS
    columns_info = describe_columns(frame)
    column_names = [str(name) for name in frame.columns]
    info_by_name = {info.name: info for info in columns_info}
    scanned_names = column_names[:max_columns]
    columns_truncated = len(column_names) > max_columns

    candidates: list[Insight] = []
    seen: set[tuple[str, tuple[str, ...], str]] = set()
    kind_counts: dict[str, int] = {}
    limitations: list[str] = []

    def add(insight: Insight) -> bool:
        key = (insight.kind, tuple(insight.columns), insight.id)
        if key in seen:
            return False
        if kind_counts.get(insight.kind, 0) >= _KIND_CAPS.get(insight.kind, 3):
            return False
        seen.add(key)
        kind_counts[insight.kind] = kind_counts.get(insight.kind, 0) + 1
        candidates.append(insight)
        return True

    if row_count == 0 or column_count == 0:
        return DatasetInsightsResponse(
            dataset_id=dataset_id,
            row_count=row_count,
            column_count=column_count,
            insights=[],
            limits=InsightLimits(
                max_insights=max_insights,
                max_columns_scanned=max_columns,
                max_correlation_columns=max_correlation_columns,
                insights_truncated=False,
                columns_truncated=columns_truncated,
            ),
            limitations=["The dataset has no rows or no columns to analyse."],
        )

    if columns_truncated:
        limitations.append(
            f"Per-column checks were limited to the first {max_columns} columns."
        )
    if row_count < MIN_ROWS_FOR_STATS:
        limitations.append(
            f"The dataset has fewer than {MIN_ROWS_FOR_STATS} rows, so statistical "
            "insights are limited."
        )

    # ---- Data quality: duplicates ---------------------------------------
    duplicate_count = int(frame.duplicated().sum())
    if duplicate_count > 0:
        pct = duplicate_count / row_count * 100
        severity: InsightSeverity = (
            "low"
            if small_sample
            else "high" if pct >= 5.0 else "medium" if pct >= 1.0 else "low"
        )
        add(
            _make_insight(
                category="data_quality",
                kind="duplicate_rows",
                title="Duplicate rows detected",
                description=(
                    f"{duplicate_count} row(s) repeat an earlier row across all "
                    f"columns ({pct:.1f}% of the dataset)."
                ),
                severity=severity,
                confidence="low" if small_sample else "high",
                confidence_note=(
                    "Exact duplicate count on a small dataset (<5 rows)."
                    if small_sample
                    else "Exact duplicate count across all columns."
                ),
                columns=[],
                evidence=[
                    ("duplicate_rows", duplicate_count, None),
                    ("duplicate_percentage", pct, "%"),
                    ("row_count", row_count, None),
                ],
                sample_size=row_count,
                scope=f"All {row_count} rows",
                detection_method="Exact full-row duplicate comparison.",
                suggested_action=(
                    "Review whether duplicates are valid records; use the Prepare "
                    "page to drop exact duplicates if appropriate."
                ),
            )
        )

    # ---- Per-column checks ----------------------------------------------
    column_meta: dict[str, dict[str, Any]] = {}
    for name in scanned_names:
        series = frame[name]
        info = info_by_name.get(name)
        kind = info.kind if info is not None else "string"
        non_null = int(series.notna().sum())
        missing = row_count - non_null
        items = _sorted_counts(series) if non_null else []
        unique = len(items)
        column_meta[name] = {
            "kind": kind,
            "non_null": non_null,
            "unique": unique,
            "items": items,
        }

        if missing > 0:
            missing_pct = missing / row_count * 100
            if non_null == 0:
                add(
                    _make_insight(
                        category="data_quality",
                        kind="fully_missing_column",
                        title=f"Column '{name}' is empty",
                        description=(
                            f"Every value in '{name}' is missing ({missing} of "
                            f"{row_count} rows)."
                        ),
                        severity="high",
                        confidence="high",
                        confidence_note="Direct missing-value count over all rows.",
                        columns=[name],
                        evidence=[
                            ("missing_count", missing, None),
                            ("missing_percentage", missing_pct, "%"),
                            ("row_count", row_count, None),
                        ],
                        sample_size=row_count,
                        scope=f"All {row_count} rows",
                        detection_method="Null/missing count per column.",
                        suggested_action=(
                            "Consider dropping the column or collecting values before "
                            "using it in analysis."
                        ),
                    )
                )
            elif missing_pct >= _MISSING_PERCENT_THRESHOLD:
                severity = (
                    "low"
                    if small_sample
                    else "high" if missing_pct >= 50.0 else "medium"
                )
                add(
                    _make_insight(
                        category="data_quality",
                        kind="missing_concentration",
                        title=f"Missing values in '{name}'",
                        description=(
                            f"{missing} of {row_count} values ({missing_pct:.1f}%) are "
                            f"missing in column '{name}'."
                        ),
                        severity=severity,
                        confidence="low" if small_sample else "high",
                        confidence_note=(
                            "Direct missing-value count on a small dataset (<5 rows)."
                            if small_sample
                            else "Direct missing-value count over all rows."
                        ),
                        columns=[name],
                        evidence=[
                            ("missing_count", missing, None),
                            ("missing_percentage", missing_pct, "%"),
                            ("non_null_count", non_null, None),
                        ],
                        sample_size=row_count,
                        scope=f"All {row_count} rows",
                        detection_method="Null/missing count per column.",
                        suggested_action=(
                            "Review whether the gap is expected; filter, fill, or drop "
                            "the column in Prepare before drawing conclusions."
                        ),
                    )
                )

        if non_null == 0:
            continue

        if unique == 1 and non_null >= 2:
            add(
                _make_insight(
                    category="data_quality",
                    kind="constant_column",
                    title=f"Column '{name}' is constant",
                    description=(
                        f"Column '{name}' has the same non-missing value in all "
                        f"{non_null} populated row(s)."
                    ),
                    severity="low",
                    confidence="low" if small_sample else "high",
                    confidence_note=(
                        "Distinct-value count on a small dataset (<5 rows)."
                        if small_sample
                        else "Distinct-value count over non-missing values."
                    ),
                    columns=[name],
                    evidence=[
                        ("unique_count", unique, None),
                        ("non_null_count", non_null, None),
                    ],
                    sample_size=non_null,
                    scope=f"{non_null} non-missing rows",
                    detection_method="Distinct-value count.",
                    suggested_action=(
                        "A constant column cannot differentiate rows; keep it only if "
                        "it is needed as metadata."
                    ),
                )
            )
            continue

        if non_null >= 2:
            top_value, top_count = items[0] if items else (None, 0)
            top_share = top_count / non_null
            if (
                unique > 1
                and non_null >= 10
                and top_share >= _NEAR_CONSTANT_SHARE_THRESHOLD
            ):
                add(
                    _make_insight(
                        category="data_quality",
                        kind="near_constant_column",
                        title=f"Column '{name}' is near-constant",
                        description=(
                            f"{top_share * 100:.1f}% of populated values in '{name}' "
                            f"share one value across {non_null} rows."
                        ),
                        severity="low",
                        confidence="high",
                        confidence_note="Dominant-value share over non-missing values.",
                        columns=[name],
                        evidence=[
                            ("dominant_share_percentage", top_share * 100, "%"),
                            ("unique_count", unique, None),
                            ("non_null_count", non_null, None),
                        ],
                        sample_size=non_null,
                        scope=f"{non_null} non-missing rows",
                        detection_method="Dominant-value frequency share.",
                        suggested_action=(
                            "Check whether the column varies enough to be useful for "
                            "segmentation or comparison."
                        ),
                    )
                )

            if (
                kind == "string"
                and non_null >= 10
                and unique >= _HIGH_CARDINALITY_THRESHOLD
                and unique / non_null >= 0.9
            ):
                add(
                    _make_insight(
                        category="data_quality",
                        kind="high_cardinality_column",
                        title=f"Column '{name}' is nearly all unique",
                        description=(
                            f"Column '{name}' has {unique} distinct values across "
                            f"{non_null} populated rows, suggesting an identifier or "
                            "free-text field."
                        ),
                        severity="low",
                        confidence="medium",
                        confidence_note="High distinct-value ratio; review column meaning.",
                        columns=[name],
                        evidence=[
                            ("unique_count", unique, None),
                            ("unique_ratio_percentage", unique / non_null * 100, "%"),
                            ("non_null_count", non_null, None),
                        ],
                        sample_size=non_null,
                        scope=f"{non_null} non-missing rows",
                        detection_method="Distinct-value ratio on string columns.",
                        suggested_action=(
                            "Use this column for filtering or lookup rather than "
                            "grouping; confirm it is not a hidden identifier."
                        ),
                    )
                )

            if kind == "string":
                inconsistency = _format_inconsistency(series)
                if inconsistency is not None:
                    date_ratio, numeric_ratio, sample_size = inconsistency
                    if date_ratio >= numeric_ratio and 0.2 <= date_ratio < 0.8:
                        issue = "date-like and non-date values"
                        evidence = [
                            ("date_like_percentage", date_ratio * 100, "%"),
                            ("numeric_like_percentage", numeric_ratio * 100, "%"),
                            ("sample_size", sample_size, None),
                        ]
                    else:
                        issue = "numeric-looking and non-numeric values"
                        evidence = [
                            ("numeric_like_percentage", numeric_ratio * 100, "%"),
                            ("date_like_percentage", date_ratio * 100, "%"),
                            ("sample_size", sample_size, None),
                        ]
                    add(
                        _make_insight(
                            category="data_quality",
                            kind="format_inconsistency",
                            title=f"Mixed formats in '{name}'",
                            description=(
                                f"Sampled values in '{name}' include {issue}, which "
                                "may indicate inconsistent entry or formatting."
                            ),
                            severity="low",
                            confidence="medium",
                            confidence_note="Based on a bounded sample of non-missing values.",
                            columns=[name],
                            evidence=evidence,
                            sample_size=sample_size,
                            scope=f"Sample of up to {SAMPLE_FOR_FORMAT} non-missing values",
                            detection_method="Sampled parse-rate check for date and numeric formats.",
                            suggested_action=(
                                "Review the column format and standardize values before "
                                "using it in filters or grouping."
                            ),
                        )
                    )

        # Dominant category business insight.
        if (
            kind == "string"
            and non_null >= MIN_ROWS_FOR_STATS
            and 2 <= unique <= 20
        ):
            top_value, top_count = items[0] if items else (None, 0)
            top_share = top_count / non_null
            if _DOMINANT_SHARE_THRESHOLD <= top_share < _NEAR_CONSTANT_SHARE_THRESHOLD:
                severity = "medium" if top_share >= 0.7 else "low"
                confidence: InsightConfidence = "high" if non_null >= 30 else "medium"
                add(
                    _make_insight(
                        category="business_insight",
                        kind="dominant_category",
                        title=f"'{_display(top_value, 50)}' dominates '{name}'",
                        description=(
                            f"'{_display(top_value, 60)}' accounts for {top_share * 100:.1f}% "
                            f"of populated rows in '{name}' ({top_count} of {non_null})."
                        ),
                        severity=severity,
                        confidence=confidence,
                        confidence_note="Category frequency share over non-missing values.",
                        columns=[name],
                        evidence=[
                            ("dominant_value", _display(top_value, 80), None),
                            ("dominant_count", top_count, None),
                            ("dominant_share_percentage", top_share * 100, "%"),
                            ("category_count", unique, None),
                        ],
                        sample_size=non_null,
                        scope=f"{non_null} non-missing rows",
                        detection_method="Category frequency analysis over non-null values.",
                        suggested_action=(
                            "Investigate whether this concentration reflects the "
                            "business mix or a data collection bias."
                        ),
                    )
                )

        # Numeric distribution, outliers, and value concentration.
        if kind == "numeric":
            values = _numeric_series(series)
            value_count = len(values)
            if value_count >= MIN_ROWS_FOR_STATS:
                std = float(values.std(ddof=1)) if value_count > 1 else 0.0
                skew = float(values.skew()) if value_count > 2 else float("nan")
                if math.isfinite(skew) and abs(skew) >= _SKEW_THRESHOLD:
                    severity = "medium" if abs(skew) >= 2.0 else "low"
                    confidence = "high" if value_count >= 30 else "medium"
                    direction = "right" if skew > 0 else "left"
                    add(
                        _make_insight(
                            category="statistical_pattern",
                            kind="numeric_skewness",
                            title=f"Skewed distribution in '{name}'",
                            description=(
                                f"Column '{name}' is {direction}-skewed "
                                f"(skewness {skew:.2f}); the mean "
                                f"({values.mean():.2f}) and median "
                                f"({values.median():.2f}) differ."
                            ),
                            severity=severity,
                            confidence=confidence,
                            confidence_note=(
                                f"Sample skewness over {value_count} non-missing values."
                            ),
                            columns=[name],
                            evidence=[
                                ("skewness", skew, None),
                                ("mean", values.mean(), None),
                                ("median", values.median(), None),
                                ("non_null_count", value_count, None),
                            ],
                            sample_size=value_count,
                            scope=f"{value_count} non-missing numeric rows",
                            detection_method="Sample skewness and mean/median comparison.",
                            suggested_action=(
                                "Inspect the distribution and high-end values before "
                                "relying on the mean as a typical value."
                            ),
                        )
                    )

                if value_count >= MIN_ROWS_FOR_STATS and std > 0:
                    q1 = float(values.quantile(0.25))
                    q3 = float(values.quantile(0.75))
                    iqr = q3 - q1
                    lower: float | None = None
                    upper: float | None = None
                    range_label = ""
                    method_label = ""
                    if iqr > 0:
                        lower = q1 - 1.5 * iqr
                        upper = q3 + 1.5 * iqr
                        range_label = "1.5×IQR range"
                        method_label = "1.5× interquartile range (IQR) screening."
                    else:
                        mean_value = float(values.mean())
                        lower = mean_value - 3.0 * std
                        upper = mean_value + 3.0 * std
                        range_label = "3× standard deviation range (IQR is zero)"
                        method_label = (
                            "3× standard deviation screening when the "
                            "interquartile range is zero."
                        )
                    if lower is not None and upper is not None:
                        outlier_count = int(((values < lower) | (values > upper)).sum())
                        if outlier_count > 0:
                            outlier_pct = outlier_count / value_count * 100
                            severity = (
                                "medium"
                                if outlier_count >= 3 or outlier_pct >= 5.0
                                else "low"
                            )
                            add(
                                _make_insight(
                                    category="statistical_pattern",
                                    kind="outliers",
                                    title=f"Potential outliers in '{name}'",
                                    description=(
                                        f"{outlier_count} value(s) in '{name}' fall "
                                        f"outside the {range_label} "
                                        f"({lower:.2f} to {upper:.2f}). This may be a "
                                        "valid extreme rather than an error."
                                    ),
                                    severity=severity,
                                    confidence="medium",
                                    confidence_note=(
                                        "Screening heuristic; verify each flagged value "
                                        "before treating it as an anomaly."
                                    ),
                                    columns=[name],
                                    evidence=[
                                        ("outlier_count", outlier_count, None),
                                        ("outlier_percentage", outlier_pct, "%"),
                                        ("lower_bound", lower, None),
                                        ("upper_bound", upper, None),
                                        ("non_null_count", value_count, None),
                                    ],
                                    sample_size=value_count,
                                    scope=f"{value_count} non-missing numeric rows",
                                    detection_method=method_label,
                                    suggested_action=(
                                        "Review flagged values to distinguish genuine "
                                        "extremes from data-entry errors."
                                    ),
                                )
                            )

                if value_count >= 10:
                    array = values.to_numpy(dtype=float)
                    total = float(array.sum())
                    if float(array.min()) >= 0.0 and total > 0:
                        ordered = np.sort(array)[::-1]
                        top_n = max(1, int(math.ceil(value_count * 0.1)))
                        top_share = float(ordered[:top_n].sum() / total)
                        if top_share >= _TOP_DECILE_SHARE_THRESHOLD:
                            severity = "medium" if top_share >= 0.7 else "low"
                            confidence = "high" if value_count >= 30 else "medium"
                            add(
                                _make_insight(
                                    category="business_insight",
                                    kind="value_concentration",
                                    title=f"Value concentration in '{name}'",
                                    description=(
                                        f"The largest 10% of non-missing values in "
                                        f"'{name}' ({top_n} rows) account for "
                                        f"{top_share * 100:.1f}% of the column total."
                                    ),
                                    severity=severity,
                                    confidence=confidence,
                                    confidence_note=(
                                        f"Top-decile share over {value_count} "
                                        "non-negative values."
                                    ),
                                    columns=[name],
                                    evidence=[
                                        ("top_decile_share_percentage", top_share * 100, "%"),
                                        ("top_decile_count", top_n, None),
                                        ("non_null_count", value_count, None),
                                        ("total_value", total, None),
                                    ],
                                    sample_size=value_count,
                                    scope=f"{value_count} non-missing numeric rows",
                                    detection_method="Top-decile share of total value.",
                                    suggested_action=(
                                        "Identify the rows or segments driving the "
                                        "largest share if this column represents value "
                                        "or revenue."
                                    ),
                                )
                            )

    # ---- Correlations ----------------------------------------------------
    numeric_names = [
        name
        for name, info in zip(column_names, columns_info)
        if info.kind == "numeric"
    ]
    correlation_names = numeric_names[:max_correlation_columns]
    if len(numeric_names) > max_correlation_columns:
        limitations.append(
            f"Correlation analysis was limited to the first "
            f"{max_correlation_columns} numeric columns."
        )
    if len(correlation_names) >= 2 and row_count >= MIN_ROWS_FOR_STATS:
        numeric_frame = pd.DataFrame(
            {
                name: pd.to_numeric(frame[name], errors="coerce").astype(float)
                for name in correlation_names
            }
        ).replace([np.inf, -np.inf], np.nan)
        matrix = numeric_frame.corr()
        correlation_candidates: list[tuple[float, str, str, float, int]] = []
        for first_index, first in enumerate(correlation_names):
            for second in correlation_names[first_index + 1 :]:
                if first not in matrix.index or second not in matrix.columns:
                    continue
                value = matrix.loc[first, second]
                if not isinstance(value, (int, float, np.floating)) or not math.isfinite(value):
                    continue
                if abs(float(value)) < _CORRELATION_THRESHOLD:
                    continue
                pairwise = int(
                    (numeric_frame[first].notna() & numeric_frame[second].notna()).sum()
                )
                if pairwise < MIN_ROWS_FOR_STATS:
                    continue
                correlation_candidates.append(
                    (abs(float(value)), first, second, float(value), pairwise)
                )
        correlation_candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        for _abs_value, first, second, value, pairwise in correlation_candidates:
            confidence: InsightConfidence = (
                "high" if pairwise >= 30 else "medium" if pairwise >= 10 else "low"
            )
            direction = "positive" if value > 0 else "negative"
            severity: InsightSeverity = "medium" if abs(value) >= 0.85 else "low"
            add(
                _make_insight(
                    category="statistical_pattern",
                    kind="strong_correlation",
                    title=f"Strong {direction} association: '{first}' and '{second}'",
                    description=(
                        f"'{first}' and '{second}' have a Pearson correlation of "
                        f"{value:.2f} across {pairwise} pairwise non-missing rows. "
                        "This is a linear association, not evidence of causation."
                    ),
                    severity=severity,
                    confidence=confidence,
                    confidence_note=(
                        f"Pearson r over {pairwise} pairwise non-null rows; "
                        "descriptive only."
                    ),
                    columns=[first, second],
                    evidence=[
                        ("pearson_correlation", value, None),
                        ("absolute_correlation", abs(value), None),
                        ("pairwise_rows", pairwise, None),
                        ("numeric_columns_scanned", len(correlation_names), None),
                    ],
                    sample_size=pairwise,
                    scope=(
                        f"{pairwise} rows with both values; first "
                        f"{len(correlation_names)} numeric columns"
                    ),
                    detection_method=(
                        "Pearson correlation over pairwise non-null rows; bounded "
                        "numeric column selection."
                    ),
                    suggested_action=(
                        "Investigate the relationship with a grouped or time-based "
                        "analysis; do not treat correlation as causation."
                    ),
                    discriminator=f"{first}|{second}",
                )
            )

    # ---- Group insights --------------------------------------------------
    group_columns = [
        name
        for name in scanned_names
        if column_meta.get(name, {}).get("kind") in {"string", "boolean"}
        and 2 <= column_meta.get(name, {}).get("unique", 0) <= 12
        and column_meta.get(name, {}).get("non_null", 0) >= MIN_ROWS_FOR_STATS
    ][:3]
    metric_columns = [
        name
        for name in _preferred_numeric_columns(
            [
                candidate
                for candidate in scanned_names
                if column_meta.get(candidate, {}).get("kind") == "numeric"
                and column_meta.get(candidate, {}).get("non_null", 0)
                >= MIN_ROWS_FOR_STATS
            ]
        )
    ][:2]
    pairs = [(group, metric) for group in group_columns for metric in metric_columns][:6]
    used_top_pairs: set[tuple[str, str]] = set()
    group_insight_count = 0
    for group_name, metric_name in pairs:
        if group_insight_count >= 4:
            break
        group_series = frame[group_name]
        mask = group_series.notna() & frame[metric_name].notna()
        if int(mask.sum()) < MIN_ROWS_FOR_STATS:
            continue
        labels = group_series[mask].astype("string")
        metric_values = pd.to_numeric(frame.loc[mask, metric_name], errors="coerce").astype(float)
        finite_mask = np.isfinite(metric_values.to_numpy(dtype=float))
        if int(finite_mask.sum()) < MIN_ROWS_FOR_STATS:
            continue
        labels = labels[finite_mask]
        metric_values = metric_values[finite_mask]
        grouped = pd.DataFrame({"group": labels.to_numpy(), "metric": metric_values.to_numpy()})
        counts = grouped.groupby("group", sort=True)["metric"].count()
        eligible = counts[counts >= MIN_GROUP_SIZE]
        if len(eligible) < 2:
            continue
        sample_size = int(eligible.sum())

        # Top/bottom performers by total for non-negative additive metrics.
        values_array = metric_values.to_numpy(dtype=float)
        all_non_negative = bool(values_array.size) and float(values_array.min()) >= 0.0
        totals = grouped.groupby("group", sort=True)["metric"].sum()
        totals = totals.loc[eligible.index]
        total_sum = float(totals.sum())
        if (
            (group_name, metric_name) not in used_top_pairs
            and all_non_negative
            and total_sum > 0
            and len(totals) >= 2
        ):
            top_group = max(totals.index, key=lambda key: (float(totals.loc[key]), str(key)))
            bottom_group = min(totals.index, key=lambda key: (float(totals.loc[key]), str(key)))
            top_total = float(totals.loc[top_group])
            bottom_total = float(totals.loc[bottom_group])
            if top_total > bottom_total:
                top_share = top_total / total_sum
                severity = "medium" if top_share >= 0.5 else "low"
                min_group_size = int(eligible.min())
                confidence = "medium" if min_group_size >= 10 else "low"
                add(
                    _make_insight(
                        category="business_insight",
                        kind="top_performers",
                        title=f"Top '{group_name}' by '{metric_name}' total",
                        description=(
                            f"'{_display(top_group, 60)}' has the highest total "
                            f"'{metric_name}' ({top_total:.2f}), compared with "
                            f"'{_display(bottom_group, 60)}' at {bottom_total:.2f} "
                            f"across {len(totals)} groups."
                        ),
                        severity=severity,
                        confidence=confidence,
                        confidence_note=(
                            f"Grouped sum over {sample_size} rows; smallest eligible "
                            f"group has {min_group_size} rows."
                        ),
                        columns=[group_name, metric_name],
                        evidence=[
                            ("top_group", _display(top_group, 80), None),
                            ("top_total", top_total, None),
                            ("bottom_group", _display(bottom_group, 80), None),
                            ("bottom_total", bottom_total, None),
                            ("top_share_percentage", top_share * 100, "%"),
                            ("group_count", len(totals), None),
                        ],
                        sample_size=sample_size,
                        scope=f"{sample_size} non-missing rows across {len(totals)} groups",
                        detection_method="Grouped totals over non-null rows; descriptive comparison only.",
                        suggested_action=(
                            f"Investigate what drives the difference in '{metric_name}' "
                            f"between '{_display(top_group, 40)}' and other groups."
                        ),
                        discriminator=f"{group_name}|{metric_name}",
                    )
                )
                used_top_pairs.add((group_name, metric_name))
                group_insight_count += 1

        if group_insight_count >= 4 or (group_name, metric_name) in used_top_pairs:
            continue
        means = grouped.groupby("group", sort=True)["metric"].mean().loc[eligible.index]
        if len(means) < 2:
            continue
        max_group = max(means.index, key=lambda key: (float(means.loc[key]), str(key)))
        min_group = min(means.index, key=lambda key: (float(means.loc[key]), str(key)))
        max_mean = float(means.loc[max_group])
        min_mean = float(means.loc[min_group])
        difference = max_mean - min_mean
        if abs(difference) <= 1e-12:
            continue
        relative = abs(difference) / abs(min_mean) if min_mean != 0 else None
        if relative is not None and relative < 0.25:
            continue
        severity = "medium" if (relative is None or relative >= 0.5) else "low"
        min_group_size = int(eligible.min())
        confidence = "medium" if min_group_size >= 10 else "low"
        evidence: list[tuple[str, Any, str | None]] = [
            ("highest_group", _display(max_group, 80), None),
            ("highest_mean", max_mean, None),
            ("lowest_group", _display(min_group, 80), None),
            ("lowest_mean", min_mean, None),
            ("group_count", len(means), None),
        ]
        if relative is not None:
            evidence.append(("relative_difference_percentage", relative * 100, "%"))
        add(
            _make_insight(
                category="statistical_pattern",
                kind="group_difference",
                title=f"Average '{metric_name}' differs across '{group_name}'",
                description=(
                    f"Average '{metric_name}' ranges from {min_mean:.2f} in "
                    f"'{_display(min_group, 60)}' to {max_mean:.2f} in "
                    f"'{_display(max_group, 60)}' across {len(means)} groups."
                ),
                severity=severity,
                confidence=confidence,
                confidence_note=(
                    f"Grouped mean comparison over {sample_size} rows; descriptive, "
                    "not a significance test."
                ),
                columns=[group_name, metric_name],
                evidence=evidence,
                sample_size=sample_size,
                scope=f"{sample_size} non-missing rows across {len(means)} groups",
                detection_method="Grouped mean comparison; descriptive, not a significance test.",
                suggested_action=(
                    "Compare the groups in more detail and check whether the "
                    "difference is expected for the business."
                ),
                discriminator=f"{group_name}|{metric_name}|mean",
            )
        )
        group_insight_count += 1

    # ---- Time trends -----------------------------------------------------
    datetime_columns = [
        name
        for name in scanned_names
        if column_meta.get(name, {}).get("kind") == "datetime"
    ]
    if not datetime_columns:
        limitations.append(
            "No valid datetime column was detected; time-trend insights were skipped."
        )
    elif not metric_columns:
        limitations.append(
            "No numeric metric column was available; time-trend insights were skipped."
        )
    else:
        trend_found = False
        date_name = datetime_columns[0]
        metric_name = _preferred_numeric_columns(metric_columns)[0]
        try:
            parsed_dates = pd.to_datetime(
                frame[date_name], errors="coerce", format="mixed"
            )
        except Exception:
            parsed_dates = pd.Series([pd.NaT] * row_count, index=frame.index)
        metric_values_all = _aligned_numeric(frame[metric_name])
        valid_mask = parsed_dates.notna() & metric_values_all.notna()
        if int(valid_mask.sum()) >= MIN_ROWS_FOR_STATS:
            dates = parsed_dates[valid_mask]
            values = metric_values_all.loc[valid_mask]
            try:
                span_days = int((dates.max() - dates.min()).days)
            except Exception:
                span_days = 0
            if span_days >= 2:
                try:
                    if span_days > 730:
                        periods = dates.dt.to_period("Q").astype(str)
                    elif span_days > 60:
                        periods = dates.dt.to_period("M").astype(str)
                    else:
                        periods = dates.dt.strftime("%Y-%m-%d")
                    grouped = values.groupby(periods).mean().sort_index()
                except Exception:
                    grouped = pd.Series(dtype=float)
                if len(grouped) >= 3:
                    first_period = str(grouped.index[0])
                    last_period = str(grouped.index[-1])
                    first_value = float(grouped.iloc[0])
                    last_value = float(grouped.iloc[-1])
                    if math.isfinite(first_value) and math.isfinite(last_value) and first_value != last_value:
                        change = last_value - first_value
                        change_pct = (
                            change / abs(first_value) * 100
                            if first_value != 0
                            else None
                        )
                        severity = (
                            "medium"
                            if change_pct is not None and abs(change_pct) >= 25.0
                            else "low"
                        )
                        period_count = len(grouped)
                        sample_size = int(valid_mask.sum())
                        confidence = (
                            "high"
                            if period_count >= 6 and sample_size >= 30
                            else "medium"
                            if period_count >= 4
                            else "low"
                        )
                        evidence: list[tuple[str, Any, str | None]] = [
                            ("first_period", first_period, None),
                            ("last_period", last_period, None),
                            ("first_value", first_value, None),
                            ("last_value", last_value, None),
                            ("absolute_change", change, None),
                            ("period_count", period_count, None),
                        ]
                        if change_pct is not None:
                            evidence.append(("change_percentage", change_pct, "%"))
                        trend_found = add(
                            _make_insight(
                                category="statistical_pattern",
                                kind="time_trend",
                                title=f"Time trend in '{metric_name}'",
                                description=(
                                    f"Average '{metric_name}' changed from "
                                    f"{first_value:.2f} in {first_period} to "
                                    f"{last_value:.2f} in {last_period} across "
                                    f"{period_count} periods."
                                ),
                                severity=severity,
                                confidence=confidence,
                                confidence_note=(
                                    f"First-vs-last period comparison over {period_count} "
                                    f"periods and {sample_size} rows."
                                ),
                                columns=[date_name, metric_name],
                                evidence=evidence,
                                sample_size=sample_size,
                                scope=(
                                    f"{sample_size} rows with both date and metric; "
                                    f"{period_count} time periods"
                                ),
                                detection_method=(
                                    "Time-bucketed average comparison between first and "
                                    "last period; descriptive, no forecast."
                                ),
                                suggested_action=(
                                    "Inspect the periods and segments driving the change; "
                                    "this is a descriptive trend, not a forecast."
                                ),
                                discriminator=f"{date_name}|{metric_name}",
                            )
                        )
        if not trend_found:
            limitations.append(
                "A time trend was not reported because the date/metric combination "
                "had too few periods or no material change."
            )

    # ---- Ordering, dedupe, and bounds -----------------------------------
    candidates.sort(
        key=lambda insight: (
            _SEVERITY_RANK[insight.severity],
            _CATEGORY_RANK[insight.category],
            insight.kind,
            tuple(insight.columns),
            insight.id,
        )
    )
    unique_candidates: list[Insight] = []
    seen_ids: set[str] = set()
    for insight in candidates:
        if insight.id in seen_ids:
            continue
        seen_ids.add(insight.id)
        unique_candidates.append(insight)
    insights_truncated = len(unique_candidates) > max_insights
    selected = unique_candidates[:max_insights]
    if insights_truncated:
        limitations.append(
            f"Only the top {max_insights} insights are shown; additional "
            "candidates were omitted."
        )
    if not selected:
        limitations.append(
            "No strong insights were detected with the available columns and "
            "configured bounds."
        )
    limitations.append(
        "Insights are descriptive deterministic findings; they are not causal or "
        "predictive claims."
    )

    return DatasetInsightsResponse(
        dataset_id=dataset_id,
        row_count=row_count,
        column_count=column_count,
        insights=selected,
        limits=InsightLimits(
            max_insights=max_insights,
            max_columns_scanned=max_columns,
            max_correlation_columns=max_correlation_columns,
            insights_truncated=insights_truncated,
            columns_truncated=columns_truncated,
        ),
        limitations=limitations,
    )


__all__ = [
    "DEFAULT_MAX_COLUMNS",
    "DEFAULT_MAX_CORRELATION_COLUMNS",
    "DEFAULT_MAX_INSIGHTS",
    "MIN_ROWS_FOR_STATS",
    "build_dataset_insights",
]
