"""Explicit privacy-safe projections for report composition.

Every function in this module reads verified backend models and produces only
report-safe values. It never loads datasets, executes queries, or calls a
model. Raw dataset previews, frequent-value lists, SQL, bound parameters,
storage paths and credentials never enter these projections.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from datetime import datetime
import re
from typing import Any

from datapilot.data.profiling import ColumnInfo
from datapilot.data.session_store import DatasetMetadata
from datapilot.reports.limits import ReportLimits
from datapilot.schemas.ask import AskPlan
from datapilot.schemas.quality import DatasetQualityResponse
from datapilot.schemas.insights import DatasetInsightsResponse, InsightNarrative
from datapilot.schemas.reports import (
    REDACTED_TEXT,
    ReportAnalysisSection,
    ReportCategoricalColumnMetrics,
    ReportCellValue,
    ReportColumnKindCounts,
    ReportColumnQuality,
    ReportColumnSummary,
    ReportCorrelationPair,
    ReportCorrelationSummary,
    ReportDataQualitySummary,
    ReportDatasetSummary,
    ReportDescriptiveMetrics,
    ReportDuplicateSummary,
    ReportExecutiveSummary,
    ReportInsight,
    ReportInsightEvidence,
    ReportInsightsSection,
    ReportLineage,
    ReportMethodology,
    ReportMissingSummary,
    ReportNarrativeItem,
    ReportNarrativeSection,
    ReportNumericColumnMetrics,
    ReportPipelineStep,
    ReportPreparationEffect,
    ReportQualityWarning,
    ReportTruncationMetadata,
)


_QUOTED_PATTERN = re.compile(r"(['\"])(.*?)\1")


def redact_quoted(text: str, allowed_columns: Sequence[str]) -> str:
    """Redact quoted non-column values while preserving schema column names."""

    allowed = set(allowed_columns)

    def replace(match: re.Match[str]) -> str:
        inner = match.group(2)
        return match.group(0) if inner in allowed else REDACTED_TEXT

    return _QUOTED_PATTERN.sub(replace, text)


def safe_text(value: object, limit: int) -> tuple[str, bool]:
    """Return printable, single-line text bounded to ``limit`` characters."""

    if value is None:
        return "", True
    text = str(value).replace("\r", " ").replace("\n", " ").replace("\t", " ")
    cleaned = "".join(
        character if character.isprintable() else " " for character in text
    )
    cleaned = " ".join(cleaned.split())
    if not cleaned:
        return "—", True
    if len(cleaned) <= limit:
        return cleaned, False
    if limit <= 1:
        return cleaned[:limit], True
    return cleaned[: limit - 1] + "…", True


def safe_required(value: object, limit: int, *, fallback: str = "—") -> str:
    text, _truncated = safe_text(value, limit)
    return text or fallback


def safe_optional(value: object, limit: int) -> tuple[str | None, bool]:
    if value is None:
        return None, False
    text, truncated = safe_text(value, limit)
    return (None if text == "—" else text), truncated


def _safe_finite(value: object) -> int | float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    return None


def safe_cell(
    value: object,
    max_chars: int,
    *,
    include_text: bool = False,
) -> tuple[ReportCellValue, bool, bool]:
    """Project one verified cell to a bounded report-safe scalar."""

    if value is None:
        return None, False, False
    if isinstance(value, bool):
        return value, False, False
    if isinstance(value, int) and not isinstance(value, bool):
        return value, False, False
    if isinstance(value, float):
        return (_safe_finite(value), False, value is None or not math.isfinite(value))
    if isinstance(value, str):
        if not include_text:
            return REDACTED_TEXT, True, False
        text, truncated = safe_text(value, max_chars)
        return text, truncated, False
    return "[omitted]", False, True


def safe_text_list(
    values: Sequence[object] | None,
    *,
    max_items: int,
    max_chars: int,
) -> tuple[list[str], bool]:
    if not values:
        return [], False
    kept: list[str] = []
    any_truncated = False
    for value in values[:max_items]:
        text, truncated = safe_text(value, max_chars)
        kept.append(text)
        any_truncated = any_truncated or truncated
    return kept, len(values) > max_items or any_truncated


def project_dataset(
    metadata: DatasetMetadata,
    columns: Sequence[ColumnInfo],
    *,
    limits: ReportLimits,
    truncation: ReportTruncationMetadata,
) -> ReportDatasetSummary:
    filename = safe_required(metadata.filename, 255)
    column_records = [
        ReportColumnSummary(name=safe_required(info.name, 128), kind=info.kind)
        for info in columns[: limits.max_columns]
    ]
    columns_truncated = len(columns) > limits.max_columns
    if columns_truncated:
        truncation.columns_truncated = True
        truncation.notes.append(
            f"Dataset column list was limited to {limits.max_columns} columns."
        )

    effects = (metadata.preparation_effects or [])[: limits.max_evidence_items]
    effect_records = [
        ReportPreparationEffect(
            kind=safe_required(effect.kind, 64),
            rows_before=effect.rows_before,
            rows_after=effect.rows_after,
            column_count_before=len(effect.columns_before),
            column_count_after=len(effect.columns_after),
        )
        for effect in effects
    ]
    effects_truncated = len(metadata.preparation_effects or []) > len(effects)
    return ReportDatasetSummary(
        dataset_id=metadata.dataset_id,
        filename=filename,
        file_type=metadata.file_type,
        row_count=metadata.row_count,
        column_count=metadata.column_count,
        created_at=metadata.created_at,
        expires_at=metadata.expires_at,
        columns=column_records,
        columns_truncated=columns_truncated,
        lineage=ReportLineage(
            is_derived=metadata.parent_dataset_id is not None,
            parent_dataset_id=metadata.parent_dataset_id,
            operation_id=(
                safe_required(metadata.operation_id, 64)
                if metadata.operation_id is not None
                else None
            ),
            plan_hash=(
                safe_required(metadata.plan_hash, 64)
                if metadata.plan_hash is not None
                else None
            ),
            preparation_effects=effect_records,
            preparation_effects_truncated=effects_truncated,
        ),
    )


def project_quality(
    quality: DatasetQualityResponse,
    *,
    limits: ReportLimits,
    truncation: ReportTruncationMetadata,
) -> ReportDataQualitySummary:
    columns = [
        ReportColumnQuality(
            name=safe_required(column.name, 128),
            data_type=safe_required(column.data_type, 32),
            missing_count=column.missing_count,
            missing_percentage=column.missing_percentage,
            unique_count=(
                column.categorical_statistics.unique_count
                if column.categorical_statistics is not None
                else None
            ),
        )
        for column in quality.columns[: limits.max_columns]
    ]
    columns_truncated = len(quality.columns) > limits.max_columns
    if columns_truncated:
        truncation.columns_truncated = True

    warnings = [
        ReportQualityWarning(
            code=safe_required(warning.code, 64),
            message=safe_required(warning.message, 300),
            column=(
                safe_required(warning.column, 128)
                if warning.column is not None
                else None
            ),
        )
        for warning in quality.warnings[: limits.max_quality_warnings]
    ]
    warnings_truncated = len(quality.warnings) > limits.max_quality_warnings
    if warnings_truncated:
        truncation.quality_warnings_truncated = True
        truncation.notes.append(
            f"Quality warnings were limited to {limits.max_quality_warnings} entries."
        )

    return ReportDataQualitySummary(
        missing=ReportMissingSummary(
            total_cells=quality.missing.total_cells,
            missing_cells=quality.missing.missing_cells,
            missing_percentage=quality.missing.missing_percentage,
            columns_with_missing=quality.missing.columns_with_missing,
            complete_columns=quality.missing.complete_columns,
        ),
        duplicates=ReportDuplicateSummary(
            duplicate_rows=quality.duplicates.duplicate_rows,
            duplicate_percentage=quality.duplicates.duplicate_percentage,
        ),
        columns=columns,
        columns_truncated=columns_truncated,
        warnings=warnings,
        warnings_truncated=warnings_truncated,
    )


def project_descriptive(
    quality: DatasetQualityResponse,
    columns: Sequence[ColumnInfo],
    *,
    limits: ReportLimits,
    truncation: ReportTruncationMetadata,
) -> ReportDescriptiveMetrics:
    kinds = ReportColumnKindCounts(
        numeric=sum(1 for info in columns if info.kind == "numeric"),
        datetime=sum(1 for info in columns if info.kind == "datetime"),
        boolean=sum(1 for info in columns if info.kind == "boolean"),
        string=sum(1 for info in columns if info.kind == "string"),
    )

    numeric_columns: list[ReportNumericColumnMetrics] = []
    categorical_columns = []
    for column in quality.columns[: limits.max_columns]:
        statistics = column.numeric_statistics
        outliers = column.outlier_summary
        name = safe_required(column.name, 128)
        if statistics is not None:
            numeric_columns.append(
                ReportNumericColumnMetrics(
                    name=name,
                    minimum=_safe_finite(statistics.min),
                    maximum=_safe_finite(statistics.max),
                    mean=_safe_finite(statistics.mean),
                    median=_safe_finite(statistics.median),
                    standard_deviation=_safe_finite(statistics.standard_deviation),
                    outlier_count=outliers.count if outliers is not None else 0,
                    outlier_lower_bound=(
                        _safe_finite(outliers.lower_bound)
                        if outliers is not None
                        else None
                    ),
                    outlier_upper_bound=(
                        _safe_finite(outliers.upper_bound)
                        if outliers is not None
                        else None
                    ),
                )
            )
        elif column.categorical_statistics is not None:
            categorical_columns.append(
                ReportCategoricalColumnMetrics(
                    name=name,
                    unique_count=column.categorical_statistics.unique_count,
                )
            )

    pairs: list[tuple[float, str, str]] = []
    matrix = quality.correlation.matrix
    names = list(matrix)
    for first_index, first in enumerate(names):
        for second in names[first_index + 1 :]:
            value = matrix.get(first, {}).get(second)
            if isinstance(value, (int, float)) and math.isfinite(float(value)):
                pairs.append((abs(float(value)), first, second))
    pairs.sort(key=lambda item: (-item[0], item[1], item[2]))
    pairs_truncated = len(pairs) > limits.max_correlation_pairs
    if pairs_truncated:
        truncation.correlation_pairs_truncated = True
        truncation.notes.append(
            f"Correlation highlights were limited to {limits.max_correlation_pairs} pairs."
        )
    strongest_pairs = [
        ReportCorrelationPair(
            first_column=safe_required(first, 128),
            second_column=safe_required(second, 128),
            correlation=float(matrix[first][second]),
        )
        for _abs_value, first, second in pairs[: limits.max_correlation_pairs]
    ]

    return ReportDescriptiveMetrics(
        column_kinds=kinds,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        correlation=ReportCorrelationSummary(
            available=quality.correlation.available,
            truncated=quality.correlation.truncated,
            scanned_columns=len(names),
            strongest_pairs=strongest_pairs,
            pairs_truncated=pairs_truncated,
        ),
    )


def project_insights(
    response: DatasetInsightsResponse,
    *,
    limits: ReportLimits,
    truncation: ReportTruncationMetadata,
    include_text_values: bool = False,
) -> ReportInsightsSection:
    insights: list[ReportInsight] = []
    text_truncated = False
    for insight in response.insights[: limits.max_insights]:
        columns = [safe_required(column, 128) for column in insight.columns[:10]]
        if include_text_values:
            title, title_truncated = safe_text(insight.title, 160)
            description, description_truncated = safe_text(insight.description, 600)
            confidence_note, confidence_truncated = safe_text(insight.confidence_note, 240)
            scope, scope_truncated = safe_text(insight.scope, 240)
            method, method_truncated = safe_text(insight.detection_method, 240)
            action, action_truncated = safe_text(insight.suggested_action, 300)
        else:
            title, title_truncated = safe_text(redact_quoted(insight.title, columns), 160)
            description, description_truncated = safe_text(redact_quoted(insight.description, columns), 600)
            confidence_note, confidence_truncated = safe_text(redact_quoted(insight.confidence_note, columns), 240)
            scope, scope_truncated = safe_text(redact_quoted(insight.scope, columns), 240)
            method, method_truncated = safe_text(redact_quoted(insight.detection_method, columns), 240)
            action, action_truncated = safe_text(redact_quoted(insight.suggested_action, columns), 300)
        text_truncated = any(
            (
                title_truncated,
                description_truncated,
                confidence_truncated,
                scope_truncated,
                method_truncated,
                action_truncated,
            )
        )
        evidence: list[ReportInsightEvidence] = []
        for item in insight.evidence[: limits.max_evidence_items]:
            metric, metric_truncated = safe_text(item.metric, 80)
            value, value_truncated, omitted = safe_cell(
                item.value,
                limits.max_cell_text_chars,
                include_text=include_text_values,
            )
            unit, unit_truncated = safe_optional(item.unit, 24)
            text_truncated = text_truncated or any(
                (metric_truncated, value_truncated, unit_truncated)
            )
            evidence.append(
                ReportInsightEvidence(
                    metric=metric or "detail",
                    value=value,
                    unit=unit,
                )
            )
            if omitted:
                text_truncated = True
        insights.append(
            ReportInsight(
                id=insight.id,
                category=insight.category,
                kind=insight.kind,
                title=title or "Insight",
                description=description or "Verified finding.",
                severity=insight.severity,
                confidence=insight.confidence,
                confidence_note=confidence_note or "Verified backend finding.",
                columns=columns,
                evidence=evidence,
                sample_size=insight.sample_size,
                scope=scope or "Verified dataset snapshot",
                detection_method=method or "Deterministic detection.",
                suggested_action=action or "Review the supporting evidence.",
            )
        )

    insights_truncated = (
        response.limits.insights_truncated
        or len(response.insights) > limits.max_insights
    )
    if insights_truncated:
        truncation.insights_truncated = True
        truncation.notes.append(
            f"Report insights were limited to {limits.max_insights} findings."
        )
    limitations, _limits_truncated = safe_text_list(
        response.limitations,
        max_items=20,
        max_chars=limits.max_text_chars,
    )
    return ReportInsightsSection(
        insights=insights,
        insights_truncated=insights_truncated,
        text_values_truncated=text_truncated,
        limitations=limitations,
    )


def project_analysis(
    label: str | None,
    plan_summary: AskPlan,
    result: Any,
    pipeline_steps: Sequence[Any],
    *,
    limits: ReportLimits,
    fallback_label: str,
    truncation: ReportTruncationMetadata,
    include_text_values: bool = False,
) -> ReportAnalysisSection:
    label_text = safe_required(label or fallback_label, 120)
    columns_used, _columns_truncated = safe_text_list(
        result.columns_used,
        max_items=100,
        max_chars=128,
    )
    output_columns, _output_truncated = safe_text_list(
        list(result.rows[0].keys()) if result.rows else [],
        max_items=100,
        max_chars=128,
    )
    rows: list[dict[str, ReportCellValue]] = []
    text_truncated = False
    cells_omitted = 0
    for row in result.rows[: limits.max_analysis_rows]:
        projected_row: dict[str, ReportCellValue] = {}
        for key, value in row.items():
            safe_key, key_truncated = safe_text(key, 128)
            cell, cell_truncated, omitted = safe_cell(
                value,
                limits.max_cell_text_chars,
                include_text=include_text_values,
            )
            text_truncated = text_truncated or key_truncated or cell_truncated
            cells_omitted += int(omitted)
            projected_row[safe_key or "value"] = cell
        rows.append(projected_row)
    rows_truncated = (
        result.execution.truncated or len(result.rows) > limits.max_analysis_rows
    )
    if rows_truncated:
        truncation.analysis_rows_truncated = True
    evidence, evidence_truncated = safe_text_list(
        result.evidence,
        max_items=limits.max_evidence_items,
        max_chars=limits.max_text_chars,
    )
    limitations, limitations_truncated = safe_text_list(
        result.limitations,
        max_items=limits.max_evidence_items,
        max_chars=limits.max_text_chars,
    )
    if evidence_truncated or limitations_truncated:
        truncation.notes.append(
            "Analysis evidence or limitations were shortened for the report."
        )

    step_records: list[ReportPipelineStep] = []
    for step in pipeline_steps[:8]:
        step_evidence, _ = safe_text_list(
            step.evidence,
            max_items=limits.max_evidence_items,
            max_chars=limits.max_text_chars,
        )
        step_limitations, _ = safe_text_list(
            step.limitations,
            max_items=limits.max_evidence_items,
            max_chars=limits.max_text_chars,
        )
        step_output, _ = safe_text_list(
            step.output_columns,
            max_items=100,
            max_chars=128,
        )
        step_records.append(
            ReportPipelineStep(
                step_id=safe_required(step.step_id, 32),
                input=safe_required(step.input, 32),
                operation=safe_required(step.operation, 64),
                output_columns=step_output,
                matched_row_count=step.matched_row_count,
                result_row_count=step.result_row_count,
                truncated=step.execution.truncated,
                evidence=step_evidence,
                limitations=step_limitations,
            )
        )

    return ReportAnalysisSection(
        label=label_text,
        plan=plan_summary,
        operation=safe_required(result.operation, 64),
        columns_used=columns_used,
        output_columns=output_columns,
        matched_row_count=result.matched_row_count,
        result_row_count=result.result_row_count,
        row_limit=result.execution.row_limit,
        engine_truncated=result.execution.truncated,
        rows=rows,
        rows_returned=len(rows),
        rows_truncated=rows_truncated,
        text_values_truncated=text_truncated,
        cells_omitted=cells_omitted,
        evidence=evidence,
        limitations=limitations,
        pipeline_steps=step_records,
    )


def project_narrative(
    narrative: InsightNarrative | None,
    *,
    status: str,
    reason: str | None,
    limits: ReportLimits,
    truncation: ReportTruncationMetadata,
    include_text_values: bool = False,
) -> ReportNarrativeSection:
    if narrative is None:
        return ReportNarrativeSection(
            status=status,
            reason=safe_required(reason or "not_requested", 200),
            items=[],
            follow_up_questions=[],
        )
    headline, headline_truncated = safe_text(
        narrative.headline if include_text_values else redact_quoted(narrative.headline, ()),
        240,
    )
    overview, overview_truncated = safe_text(
        narrative.overview if include_text_values else redact_quoted(narrative.overview, ()),
        1200,
    )
    items = []
    for item in narrative.insights[: limits.max_insights]:
        explanation, explanation_truncated = safe_text(
            item.explanation if include_text_values else redact_quoted(item.explanation, ()),
            700,
        )
        action, action_truncated = safe_optional(
            (
                item.suggested_action
                if include_text_values
                else redact_quoted(item.suggested_action or "", ())
            ),
            300,
        )
        items.append(
            ReportNarrativeItem(
                insight_id=safe_required(item.insight_id, 64),
                explanation=explanation or "Verified insight.",
                suggested_action=action,
            )
        )
    questions, questions_truncated = safe_text_list(
        narrative.follow_up_questions,
        max_items=5,
        max_chars=240,
    )
    if any((headline_truncated, overview_truncated, explanation_truncated, action_truncated, questions_truncated)):
        truncation.narrative_truncated = True
    return ReportNarrativeSection(
        status="included",
        source=narrative.source,
        headline=headline or "Verified insights",
        overview=overview or "Verified findings are summarised below.",
        items=items,
        follow_up_questions=questions,
    )


def compose_executive_summary(
    *,
    metadata: DatasetMetadata,
    quality: DatasetQualityResponse,
    insights: DatasetInsightsResponse | None,
    analysis_count: int,
    limits: ReportLimits,
) -> ReportExecutiveSummary:
    filename = safe_required(metadata.filename, 255)
    missing = quality.missing
    duplicates = quality.duplicates
    insight_count = len(insights.insights) if insights is not None else 0
    high_count = (
        sum(1 for item in insights.insights if item.severity == "high")
        if insights is not None
        else 0
    )
    text = (
        f"Dataset {filename} contains {metadata.row_count:,} rows and "
        f"{metadata.column_count:,} columns. Quality review found "
        f"{missing.missing_cells:,} missing cells ({missing.missing_percentage:.1f}%) "
        f"and {duplicates.duplicate_rows:,} duplicate rows. The deterministic "
        f"insights engine reported {insight_count} finding(s), including "
        f"{high_count} high-severity finding(s). "
        f"{analysis_count} explicit analysis section(s) are included."
    )
    safe_value, _truncated = safe_text(text, 2000)
    highlights = [
        f"Rows: {metadata.row_count:,}; columns: {metadata.column_count:,}",
        f"Missing cells: {missing.missing_cells:,} ({missing.missing_percentage:.1f}%)",
        f"Duplicate rows: {duplicates.duplicate_rows:,} ({duplicates.duplicate_percentage:.1f}%)",
        f"Insights: {insight_count} (high severity: {high_count})",
        f"Explicit analyses included: {analysis_count}",
    ]
    return ReportExecutiveSummary(
        text=safe_value or "Verified dataset summary.",
        highlights=[safe_required(item, 300) for item in highlights[:8]],
    )


def default_methodology(
    *,
    generated_at: datetime,
    limits: ReportLimits,
    truncation: ReportTruncationMetadata,
    include_text_values: bool = False,
) -> ReportMethodology:
    summary = (
        "All report values are composed from verified backend services over one "
        "dataset snapshot: profiling, quality projection, deterministic insight "
        "discovery, and explicit deterministic analysis execution. No model "
        "calculates a metric or modifies evidence."
    )
    methods = [
        "Profiling and quality: profile_dataset and build_dataset_quality.",
        "Insights: bounded build_dataset_insights over the same snapshot.",
        "Analyses: AnalysisEngine validates and executes caller-supplied plans.",
        "Narrative: optional validated InsightNarrativeService; never a source of numbers.",
    ]
    limitations = [
        "Reports are descriptive and contain no causal, predictive, or significance claims.",
        "Categorical frequent-value lists and dataset preview rows are intentionally omitted.",
        "Expired datasets cannot be reported once their session is no longer live.",
    ]
    privacy_notes = [
        (
            "Bounded text values from verified results are included; truncation "
            "flags identify omissions."
            if include_text_values
            else "Text values from verified results are redacted by default."
        ),
        "SQL, bound parameters, execution internals, storage paths and provider credentials are excluded.",
        "User-controlled text is sanitised and length-bounded before inclusion.",
        "AI narrative is validated against verified insight ids and numbers; failures fall back deterministically.",
    ]
    limitations.extend(dict.fromkeys(truncation.notes))
    return ReportMethodology(
        summary=safe_required(summary, 1200),
        methods=[safe_required(item, limits.max_text_chars) for item in methods[:20]],
        limitations=[
            safe_required(item, limits.max_text_chars)
            for item in limitations[:30]
        ],
        privacy_notes=[
            safe_required(item, limits.max_text_chars)
            for item in privacy_notes[:10]
        ],
    )


def sanitize_insights_for_narrative(
    response: DatasetInsightsResponse,
) -> DatasetInsightsResponse:
    """Return a copy safe to send to the narrative provider.

    Numeric evidence and column names are preserved; string evidence and
    quoted non-column values are redacted so the model cannot repeat raw cells.
    """

    sanitized_insights = []
    for insight in response.insights:
        columns = list(insight.columns)
        evidence = []
        for item in insight.evidence:
            value = REDACTED_TEXT if isinstance(item.value, str) else item.value
            evidence.append(item.model_copy(update={"value": value}))
        sanitized_insights.append(
            insight.model_copy(
                update={
                    "title": redact_quoted(insight.title, columns),
                    "description": redact_quoted(insight.description, columns),
                    "confidence_note": redact_quoted(insight.confidence_note, columns),
                    "scope": redact_quoted(insight.scope, columns),
                    "detection_method": redact_quoted(insight.detection_method, columns),
                    "suggested_action": redact_quoted(insight.suggested_action, columns),
                    "evidence": evidence,
                }
            )
        )
    return response.model_copy(
        update={
            "insights": sanitized_insights,
            "limitations": [redact_quoted(item, ()) for item in response.limitations],
        }
    )
