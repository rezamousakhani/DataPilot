"""Strict contracts for the deterministic insights engine and AI narrative.

Every insight value is computed by :mod:`datapilot.insights.engine`. The AI
narrative layer may only describe those verified insights; it cannot add
metrics, ids, or unsupported claims.
"""

from __future__ import annotations

import math
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

InsightCategory = Literal["data_quality", "statistical_pattern", "business_insight"]
InsightKind = Literal[
    "fully_missing_column",
    "missing_concentration",
    "duplicate_rows",
    "constant_column",
    "near_constant_column",
    "high_cardinality_column",
    "format_inconsistency",
    "numeric_skewness",
    "outliers",
    "dominant_category",
    "group_difference",
    "strong_correlation",
    "time_trend",
    "top_performers",
    "value_concentration",
]
InsightSeverity = Literal["high", "medium", "low"]
InsightConfidence = Literal["high", "medium", "low"]
NarrativeSource = Literal["ai_assisted", "deterministic_fallback"]

ShortText = Annotated[str, StringConstraints(min_length=1, max_length=240)]
NarrativeText = Annotated[str, StringConstraints(min_length=1, max_length=1200)]
FollowUpQuestion = Annotated[str, StringConstraints(min_length=1, max_length=240)]


class InsightEvidence(BaseModel):
    """One traceable metric or verified value supporting an insight."""

    model_config = ConfigDict(extra="forbid")

    metric: str = Field(min_length=1, max_length=80)
    value: int | float | str | None
    unit: str | None = Field(default=None, max_length=24)

    @field_validator("value")
    @classmethod
    def validate_value(cls, value: object) -> object:
        if isinstance(value, bool):
            raise ValueError("evidence value must not be boolean")
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("evidence value must be finite")
        if isinstance(value, str) and len(value) > 200:
            raise ValueError("evidence string is too long")
        return value


class Insight(BaseModel):
    """One bounded, deterministic, evidence-backed finding."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(pattern=r"^ins-[0-9a-f]{12}$")
    category: InsightCategory
    kind: InsightKind
    title: str = Field(min_length=1, max_length=160)
    description: str = Field(min_length=1, max_length=600)
    severity: InsightSeverity
    confidence: InsightConfidence
    confidence_note: str = Field(min_length=1, max_length=240)
    columns: list[str] = Field(max_length=10)
    evidence: list[InsightEvidence] = Field(max_length=8)
    sample_size: int = Field(ge=0)
    scope: str = Field(min_length=1, max_length=240)
    detection_method: str = Field(min_length=1, max_length=240)
    suggested_action: str = Field(min_length=1, max_length=300)

    @field_validator("columns")
    @classmethod
    def validate_columns(cls, columns: list[str]) -> list[str]:
        if any(not isinstance(column, str) or not column or len(column) > 128 for column in columns):
            raise ValueError("insight column names are invalid")
        return columns


class InsightLimits(BaseModel):
    """The bounds applied while producing one insights response."""

    model_config = ConfigDict(extra="forbid")

    max_insights: int = Field(ge=1, le=100)
    max_columns_scanned: int = Field(ge=1, le=200)
    max_correlation_columns: int = Field(ge=2, le=50)
    insights_truncated: bool
    columns_truncated: bool


class DatasetInsightsResponse(BaseModel):
    """The complete bounded set of deterministic insights for one dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    row_count: int = Field(ge=0)
    column_count: int = Field(ge=0)
    insights: list[Insight] = Field(max_length=100)
    limits: InsightLimits
    limitations: list[str] = Field(max_length=20)

    @model_validator(mode="after")
    def check_unique_ids(self) -> "DatasetInsightsResponse":
        ids = [insight.id for insight in self.insights]
        if len(ids) != len(set(ids)):
            raise ValueError("insight ids must be unique")
        return self


class InsightNarrativeItem(BaseModel):
    """AI or fallback narrative text tied to one verified insight id."""

    model_config = ConfigDict(extra="forbid", strict=True)

    insight_id: str = Field(min_length=1, max_length=64)
    explanation: str = Field(min_length=1, max_length=700)
    suggested_action: str | None = Field(default=None, max_length=300)


class InsightNarrativeDraft(BaseModel):
    """Strict model output for an insight narrative."""

    model_config = ConfigDict(extra="forbid", strict=True)

    headline: str = Field(min_length=1, max_length=240)
    overview: NarrativeText
    insights: list[InsightNarrativeItem] = Field(default_factory=list, max_length=20)
    follow_up_questions: list[FollowUpQuestion] = Field(
        default_factory=list, max_length=5
    )


class InsightNarrative(BaseModel):
    """Validated narrative over verified insights."""

    model_config = ConfigDict(extra="forbid")

    headline: str = Field(min_length=1, max_length=240)
    overview: NarrativeText
    insights: list[InsightNarrativeItem] = Field(max_length=20)
    follow_up_questions: list[FollowUpQuestion] = Field(max_length=5)
    source: NarrativeSource
    verified: bool

    @model_validator(mode="after")
    def check_verified(self) -> "InsightNarrative":
        if not self.verified:
            raise ValueError("an insight narrative is always verified")
        return self


class InsightNarrativeResponse(BaseModel):
    """The narrative response for one dataset."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    narrative: InsightNarrative


__all__ = [
    "DatasetInsightsResponse",
    "FollowUpQuestion",
    "Insight",
    "InsightCategory",
    "InsightConfidence",
    "InsightEvidence",
    "InsightKind",
    "InsightLimits",
    "InsightNarrative",
    "InsightNarrativeDraft",
    "InsightNarrativeItem",
    "InsightNarrativeResponse",
    "InsightSeverity",
    "NarrativeSource",
    "ShortText",
]
