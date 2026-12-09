"""Deterministic analysis engine: validated plans in, traceable numbers out."""

from datapilot.analysis.engine import AnalysisEngine, prepare_frame
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import AnalysisResult
from datapilot.analysis.validation import describe_columns, validate_plan

__all__ = [
    "AnalysisEngine",
    "AnalysisPlan",
    "AnalysisResult",
    "describe_columns",
    "prepare_frame",
    "validate_plan",
]
