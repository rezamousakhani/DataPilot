"""Centralized report composition limits.

Defaults come from :mod:`datapilot.schemas.reports`. A caller may pass a custom
:class:`ReportLimits` to the composer for tests or tighter deployments.
"""

from __future__ import annotations

from dataclasses import dataclass

from datapilot.schemas.reports import (
    MAX_REPORT_ANALYSES,
    MAX_REPORT_ANALYSIS_ROWS,
    MAX_REPORT_CHART_POINTS,
    MAX_REPORT_COLUMNS,
    MAX_REPORT_CORRELATION_PAIRS,
    MAX_REPORT_EVIDENCE_ITEMS,
    MAX_REPORT_INSIGHTS,
    MAX_REPORT_MODEL_BYTES,
    MAX_REPORT_QUALITY_WARNINGS,
    MAX_REPORT_TABLE_ROWS,
    MAX_REPORT_TEXT_CHARS,
    MAX_REPORT_CELL_TEXT_CHARS,
)

#: Hard ceiling for one rendered PDF report in memory.
MAX_REPORT_PDF_BYTES = 8 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class ReportLimits:
    max_analyses: int = MAX_REPORT_ANALYSES
    max_analysis_rows: int = MAX_REPORT_ANALYSIS_ROWS
    max_insights: int = MAX_REPORT_INSIGHTS
    max_columns: int = MAX_REPORT_COLUMNS
    max_quality_warnings: int = MAX_REPORT_QUALITY_WARNINGS
    max_correlation_pairs: int = MAX_REPORT_CORRELATION_PAIRS
    max_chart_points: int = MAX_REPORT_CHART_POINTS
    max_table_rows: int = MAX_REPORT_TABLE_ROWS
    max_text_chars: int = MAX_REPORT_TEXT_CHARS
    max_cell_text_chars: int = MAX_REPORT_CELL_TEXT_CHARS
    max_evidence_items: int = MAX_REPORT_EVIDENCE_ITEMS
    max_model_bytes: int = MAX_REPORT_MODEL_BYTES

    def __post_init__(self) -> None:
        for name in (
            "max_analyses",
            "max_analysis_rows",
            "max_insights",
            "max_columns",
            "max_quality_warnings",
            "max_correlation_pairs",
            "max_chart_points",
            "max_table_rows",
            "max_text_chars",
            "max_cell_text_chars",
            "max_evidence_items",
            "max_model_bytes",
        ):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


DEFAULT_REPORT_LIMITS = ReportLimits()

__all__ = ["DEFAULT_REPORT_LIMITS", "MAX_REPORT_PDF_BYTES", "ReportLimits"]
