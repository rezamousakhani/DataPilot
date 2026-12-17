"""Strict, privacy-safe report model for Phase 9.

The model is the contract between deterministic report composition and the
future PDF renderer. It contains only report-safe projections of verified
backend results: no raw dataset previews, frequent-value lists, SQL, bound
parameters, storage paths, secrets, or provider credentials.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

from datapilot.analysis.pipeline import AnalysisPipeline
from datapilot.analysis.plan import AnalysisPlan
from datapilot.schemas.ask import AskPlan
from datapilot.schemas.insights import (
    InsightCategory,
    InsightConfidence,
    InsightKind,
    InsightSeverity,
)

REPORT_VERSION = 1

#: Centralized report bounds. The composer records the effective values in the
#: report model and enforces them before returning a report.
MAX_REPORT_ANALYSES = 5
REDACTED_TEXT = "[redacted text]"
MAX_REPORT_ANALYSIS_ROWS = 25
MAX_REPORT_INSIGHTS = 20
MAX_REPORT_COLUMNS = 100
MAX_REPORT_QUALITY_WARNINGS = 20
MAX_REPORT_CORRELATION_PAIRS = 10
MAX_REPORT_CHART_POINTS = 60
MAX_REPORT_TABLE_ROWS = 25
MAX_REPORT_TEXT_CHARS = 400
MAX_REPORT_CELL_TEXT_CHARS = 120
MAX_REPORT_EVIDENCE_ITEMS = 8
MAX_REPORT_LINEAGE_EFFECTS = 20
MAX_REPORT_MODEL_BYTES = 256 * 1024

ReportSectionKey = Literal[
    "dataset",
    "executive_summary",
    "data_quality",
    "descriptive_metrics",
    "analyses",
    "insights",
    "narrative",
    "methodology",
]
ReportSectionStatus = Literal["included", "omitted", "unavailable"]
ReportNarrativeStatus = Literal["included", "omitted", "unavailable"]
ReportNarrativeSource = Literal["ai_assisted", "deterministic_fallback"]
ReportCellValue = str | int | float | bool | None

ShortText = Annotated[str, StringConstraints(min_length=1, max_length=300)]
LongText = Annotated[str, StringConstraints(min_length=1, max_length=2000)]
CellText = Annotated[str, StringConstraints(max_length=MAX_REPORT_CELL_TEXT_CHARS)]
NarrativeText = Annotated[str, StringConstraints(min_length=1, max_length=1200)]
FollowUpQuestion = Annotated[str, StringConstraints(min_length=1, max_length=240)]


def _require_aware(value: datetime) -> datetime:
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("report timestamps must be timezone-aware")
    return value


class ReportAnalysisRequest(BaseModel):
    """One explicit analysis plan/pipeline to include in a report."""

    model_config = ConfigDict(extra="forbid", strict=True)

    label: str | None = Field(default=None, min_length=1, max_length=120)
    plan: AnalysisPlan | AnalysisPipeline


class ReportRequest(BaseModel):
    """Strict request for composing one deterministic report model."""

    model_config = ConfigDict(extra="forbid", strict=True)

    title: str | None = Field(default=None, min_length=1, max_length=160)
    include_data_quality: bool = True
    include_descriptive_metrics: bool = True
    include_insights: bool = True
    include_ai_narrative: bool = False
    #: Bounded text values from verified results are off by default so raw
    #: dataset labels cannot enter a report without an explicit opt-in.
    include_text_values: bool = False
    analyses: list[ReportAnalysisRequest] = Field(
        default_factory=list, max_length=MAX_REPORT_ANALYSES
    )

    @model_validator(mode="after")
    def check_narrative_requires_insights(self) -> "ReportRequest":
        if self.include_ai_narrative and not self.include_insights:
            raise ValueError("AI narrative requires the insights section")
        return self


class ReportMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    report_version: Literal[1] = REPORT_VERSION
    generated_at: datetime
    application_name: str = Field(min_length=1, max_length=80)
    application_version: str = Field(min_length=1, max_length=32)
    title: str = Field(min_length=1, max_length=160)

    @field_validator("generated_at")
    @classmethod
    def check_generated_at(cls, value: datetime) -> datetime:
        return _require_aware(value)


class ReportPreparationEffect(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    kind: str = Field(min_length=1, max_length=64)
    rows_before: int = Field(ge=0)
    rows_after: int = Field(ge=0)
    column_count_before: int = Field(ge=0)
    column_count_after: int = Field(ge=0)


class ReportLineage(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    is_derived: bool
    parent_dataset_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    operation_id: str | None = Field(default=None, max_length=64)
    plan_hash: str | None = Field(default=None, max_length=64)
    preparation_effects: list[ReportPreparationEffect] = Field(
        max_length=MAX_REPORT_LINEAGE_EFFECTS
    )
    preparation_effects_truncated: bool = False


class ReportColumnSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, max_length=128)
    kind: Literal["numeric", "datetime", "boolean", "string"]


class ReportDatasetSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    dataset_id: str = Field(pattern=r"^[0-9a-f]{32}$")
    filename: str = Field(min_length=1, max_length=255)
    file_type: Literal["csv", "xlsx", "json"]
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    created_at: datetime
    expires_at: datetime
    columns: list[ReportColumnSummary] = Field(max_length=MAX_REPORT_COLUMNS)
    columns_truncated: bool
    lineage: ReportLineage

    @field_validator("created_at", "expires_at")
    @classmethod
    def check_timestamps(cls, value: datetime) -> datetime:
        return _require_aware(value)


class ReportExecutiveSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    text: LongText
    highlights: list[ShortText] = Field(max_length=8)


class ReportMissingSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    total_cells: int = Field(ge=0)
    missing_cells: int = Field(ge=0)
    missing_percentage: float = Field(ge=0.0, le=100.0)
    columns_with_missing: int = Field(ge=0)
    complete_columns: int = Field(ge=0)


class ReportDuplicateSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    duplicate_rows: int = Field(ge=0)
    duplicate_percentage: float = Field(ge=0.0, le=100.0)


class ReportColumnQuality(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, max_length=128)
    data_type: str = Field(min_length=1, max_length=32)
    missing_count: int = Field(ge=0)
    missing_percentage: float = Field(ge=0.0, le=100.0)
    unique_count: int | None = Field(default=None, ge=0)


class ReportQualityWarning(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    code: str = Field(min_length=1, max_length=64)
    message: str = Field(min_length=1, max_length=300)
    column: str | None = Field(default=None, max_length=128)


class ReportDataQualitySummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    missing: ReportMissingSummary
    duplicates: ReportDuplicateSummary
    columns: list[ReportColumnQuality] = Field(max_length=MAX_REPORT_COLUMNS)
    columns_truncated: bool
    warnings: list[ReportQualityWarning] = Field(
        max_length=MAX_REPORT_QUALITY_WARNINGS
    )
    warnings_truncated: bool


class ReportColumnKindCounts(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    numeric: int = Field(ge=0)
    datetime: int = Field(ge=0)
    boolean: int = Field(ge=0)
    string: int = Field(ge=0)


class ReportNumericColumnMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, max_length=128)
    minimum: int | float | None = None
    maximum: int | float | None = None
    mean: int | float | None = None
    median: int | float | None = None
    standard_deviation: int | float | None = None
    outlier_count: int = Field(ge=0)
    outlier_lower_bound: int | float | None = None
    outlier_upper_bound: int | float | None = None


class ReportCategoricalColumnMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    name: str = Field(min_length=1, max_length=128)
    unique_count: int = Field(ge=0)


class ReportCorrelationPair(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    first_column: str = Field(min_length=1, max_length=128)
    second_column: str = Field(min_length=1, max_length=128)
    correlation: float = Field(ge=-1.0, le=1.0)


class ReportCorrelationSummary(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    available: bool
    truncated: bool
    scanned_columns: int = Field(ge=0)
    strongest_pairs: list[ReportCorrelationPair] = Field(
        max_length=MAX_REPORT_CORRELATION_PAIRS
    )
    pairs_truncated: bool


class ReportDescriptiveMetrics(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    column_kinds: ReportColumnKindCounts
    numeric_columns: list[ReportNumericColumnMetrics] = Field(
        max_length=MAX_REPORT_COLUMNS
    )
    categorical_columns: list[ReportCategoricalColumnMetrics] = Field(
        max_length=MAX_REPORT_COLUMNS
    )
    correlation: ReportCorrelationSummary


class ReportInsightEvidence(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    metric: str = Field(min_length=1, max_length=80)
    value: int | float | str | None
    unit: str | None = Field(default=None, max_length=24)


class ReportInsight(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    id: str = Field(pattern=r"^ins-[0-9a-f]{12}$")
    category: InsightCategory
    kind: InsightKind
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=600)
    severity: InsightSeverity
    confidence: InsightConfidence
    confidence_note: str = Field(min_length=1, max_length=240)
    columns: list[str] = Field(max_length=10)
    evidence: list[ReportInsightEvidence] = Field(
        max_length=MAX_REPORT_EVIDENCE_ITEMS
    )
    sample_size: int = Field(ge=0)
    scope: str = Field(min_length=1, max_length=240)
    detection_method: str = Field(min_length=1, max_length=240)
    suggested_action: str = Field(min_length=1, max_length=300)


class ReportInsightsSection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    insights: list[ReportInsight] = Field(max_length=MAX_REPORT_INSIGHTS)
    insights_truncated: bool
    text_values_truncated: bool
    limitations: list[str] = Field(max_length=20)


class ReportNarrativeItem(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    insight_id: str = Field(min_length=1, max_length=64)
    explanation: str = Field(min_length=1, max_length=700)
    suggested_action: str | None = Field(default=None, max_length=300)


class ReportNarrativeSection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    status: ReportNarrativeStatus
    source: ReportNarrativeSource | None = None
    headline: str | None = Field(default=None, min_length=1, max_length=240)
    overview: NarrativeText | None = None
    items: list[ReportNarrativeItem] = Field(max_length=20)
    follow_up_questions: list[FollowUpQuestion] = Field(max_length=5)
    reason: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def check_narrative_consistency(self) -> "ReportNarrativeSection":
        if self.status == "included":
            if self.source is None or self.headline is None or self.overview is None:
                raise ValueError("included narrative requires source, headline, overview")
        else:
            if self.source is not None or self.headline is not None or self.overview is not None:
                raise ValueError("omitted/unavailable narrative must not carry content")
            if self.items or self.follow_up_questions:
                raise ValueError("omitted/unavailable narrative must not carry items")
        return self


class ReportPipelineStep(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    step_id: str = Field(min_length=1, max_length=32)
    input: str = Field(min_length=1, max_length=32)
    operation: str = Field(min_length=1, max_length=64)
    output_columns: list[str] = Field(max_length=100)
    matched_row_count: int = Field(ge=0)
    result_row_count: int = Field(ge=0)
    truncated: bool
    evidence: list[str] = Field(max_length=12)
    limitations: list[str] = Field(max_length=12)


class ReportAnalysisSection(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    label: str = Field(min_length=1, max_length=120)
    plan: AskPlan
    operation: str = Field(min_length=1, max_length=64)
    columns_used: list[str] = Field(max_length=100)
    output_columns: list[str] = Field(max_length=100)
    matched_row_count: int = Field(ge=0)
    result_row_count: int = Field(ge=0)
    row_limit: int = Field(ge=1)
    engine_truncated: bool
    rows: list[dict[str, ReportCellValue]] = Field(
        max_length=MAX_REPORT_ANALYSIS_ROWS
    )
    rows_returned: int = Field(ge=0)
    rows_truncated: bool
    text_values_truncated: bool
    cells_omitted: int = Field(ge=0)
    evidence: list[str] = Field(max_length=12)
    limitations: list[str] = Field(max_length=12)
    pipeline_steps: list[ReportPipelineStep] = Field(max_length=8)

    @model_validator(mode="after")
    def check_rows_returned(self) -> "ReportAnalysisSection":
        if self.rows_returned != len(self.rows):
            raise ValueError("rows_returned must match the included rows")
        return self


class ReportMethodology(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    summary: str = Field(min_length=1, max_length=1200)
    methods: list[str] = Field(max_length=20)
    limitations: list[str] = Field(max_length=30)
    privacy_notes: list[str] = Field(max_length=10)


class ReportSectionState(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    section: ReportSectionKey
    status: ReportSectionStatus
    reason: str | None = Field(default=None, max_length=200)


class ReportAppliedLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    max_analyses: int = Field(ge=1, le=100)
    max_analysis_rows: int = Field(ge=1, le=1000)
    max_insights: int = Field(ge=1, le=100)
    max_columns: int = Field(ge=1, le=200)
    max_table_rows: int = Field(ge=1, le=1000)
    max_chart_points: int = Field(ge=1, le=1000)
    max_text_chars: int = Field(ge=1, le=4000)
    max_model_bytes: int = Field(ge=1)


class ReportTruncationMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    analysis_rows_truncated: bool = False
    analyses_truncated: bool = False
    insights_truncated: bool = False
    quality_warnings_truncated: bool = False
    columns_truncated: bool = False
    correlation_pairs_truncated: bool = False
    narrative_truncated: bool = False
    model_truncated: bool = False
    notes: list[str] = Field(max_length=20)


class ReportModel(BaseModel):
    """The complete bounded report model produced for one dataset snapshot."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    metadata: ReportMetadata
    dataset: ReportDatasetSummary
    executive_summary: ReportExecutiveSummary
    data_quality: ReportDataQualitySummary | None = None
    descriptive_metrics: ReportDescriptiveMetrics | None = None
    analyses: list[ReportAnalysisSection] = Field(
        default_factory=list, max_length=MAX_REPORT_ANALYSES
    )
    insights: ReportInsightsSection | None = None
    narrative: ReportNarrativeSection
    methodology: ReportMethodology
    sections: list[ReportSectionState] = Field(min_length=1, max_length=16)
    truncation: ReportTruncationMetadata
    limits: ReportAppliedLimits


__all__ = [
    "MAX_REPORT_ANALYSES",
    "MAX_REPORT_ANALYSIS_ROWS",
    "MAX_REPORT_CELL_TEXT_CHARS",
    "MAX_REPORT_CHART_POINTS",
    "MAX_REPORT_COLUMNS",
    "MAX_REPORT_CORRELATION_PAIRS",
    "MAX_REPORT_EVIDENCE_ITEMS",
    "MAX_REPORT_INSIGHTS",
    "MAX_REPORT_LINEAGE_EFFECTS",
    "MAX_REPORT_MODEL_BYTES",
    "MAX_REPORT_QUALITY_WARNINGS",
    "MAX_REPORT_TABLE_ROWS",
    "MAX_REPORT_TEXT_CHARS",
    "REDACTED_TEXT",
    "REPORT_VERSION",
    "ReportAnalysisRequest",
    "ReportAnalysisSection",
    "ReportAppliedLimits",
    "ReportCategoricalColumnMetrics",
    "ReportCellValue",
    "ReportColumnKindCounts",
    "ReportColumnQuality",
    "ReportColumnSummary",
    "ReportCorrelationPair",
    "ReportCorrelationSummary",
    "ReportDataQualitySummary",
    "ReportDatasetSummary",
    "ReportDescriptiveMetrics",
    "ReportDuplicateSummary",
    "ReportExecutiveSummary",
    "ReportInsight",
    "ReportInsightEvidence",
    "ReportInsightsSection",
    "ReportLineage",
    "ReportMetadata",
    "ReportMethodology",
    "ReportMissingSummary",
    "ReportModel",
    "ReportNarrativeItem",
    "ReportNarrativeSection",
    "ReportNumericColumnMetrics",
    "ReportPipelineStep",
    "ReportPreparationEffect",
    "ReportQualityWarning",
    "ReportRequest",
    "ReportSectionKey",
    "ReportSectionState",
    "ReportSectionStatus",
    "ReportTruncationMetadata",
]
