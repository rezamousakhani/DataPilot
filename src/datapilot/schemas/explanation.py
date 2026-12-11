"""Strict explanation contracts for the AI assistant layer.

The model never supplies a number, a cell value, or prose. It returns an
``ExplanationDraft``: a short list of *claims*, and every claim only points at
something the application has already computed (a result row and column, a row
count, an applied filter). A later step validates each reference against the
actual ``AnalysisResult`` and renders the final text deterministically, so the
application, not the model, is the source of every displayed value.

``RenderedExplanation`` is the application-built result of that step. It can
represent only a verified explanation; there is no shape in which unverified
model text can reach a client.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    field_validator,
    model_validator,
)

from datapilot.analysis.plan import MAX_FILTERS, MAX_RESULT_ROWS

#: Row counts a claim may reference. Each is a field of ``AnalysisResult``.
CountField = Literal[
    "source_row_count",
    "matched_row_count",
    "result_row_count",
]

#: Where the selected claims came from. ``ai_assisted`` means the model chose
#: the references and the application validated every one of them;
#: ``deterministic_fallback`` means no model claim was used.
ExplanationSource = Literal["ai_assisted", "deterministic_fallback"]

MAX_CLAIMS = 8
MAX_EXPLANATION_TEXT_CHARS = 4000
#: Result output names are aliases of source column names (for example
#: ``count_distinct_<column>`` or ``<column>_quarter``), so they can be longer
#: than a source column name. This bound covers the longest alias the plan
#: schema can produce. Whether a referenced name actually exists in the
#: ``AnalysisResult`` is validated against the result, not here.
MAX_RESULT_COLUMN_CHARS = 256


def _require_non_blank(column: str) -> str:
    if not column.strip():
        raise ValueError("column reference must not be blank")
    return column


#: A result output column reference. Deliberately independent of the plan's
#: source ``ColumnName`` contract, which stays unchanged.
ResultColumnName = Annotated[
    str,
    StringConstraints(
        min_length=1,
        max_length=MAX_RESULT_COLUMN_CHARS,
        pattern=r"^[^\x00-\x1f\x7f]+$",
    ),
    AfterValidator(_require_non_blank),
]


class _ClaimModel(BaseModel):
    """Shared strictness for every claim: no unknown fields, no coercion."""

    model_config = ConfigDict(extra="forbid", strict=True)


class CellClaim(_ClaimModel):
    """Reference one value in one returned result row.

    The application reads the value from the result; the claim carries only
    the coordinates.
    """

    kind: Literal["cell"]
    row: int = Field(ge=0, le=MAX_RESULT_ROWS - 1)
    column: ResultColumnName


class ExtremeClaim(_ClaimModel):
    """Reference an extreme value among the returned rows.

    ``global_*`` asserts the extreme over the complete result set;
    ``displayed_*`` restricts the assertion to the rows actually returned.
    Whether a global claim is supportable is decided against
    ``AnalysisResult.execution.truncated`` and the plan's effective ordering,
    never by the model.
    """

    kind: Literal["global_max", "global_min", "displayed_max", "displayed_min"]
    row: int = Field(ge=0, le=MAX_RESULT_ROWS - 1)
    column: ResultColumnName


class CountClaim(_ClaimModel):
    """Reference one of the analysis row counts."""

    kind: Literal["count"]
    field: CountField


class FilterClaim(_ClaimModel):
    """Reference one applied filter by its position in ``filters_applied``.

    Only the position is carried. The filter's bound value is never part of a
    claim, matching the result contract, which exposes column and operator only.
    """

    kind: Literal["filter"]
    index: int = Field(ge=0, le=MAX_FILTERS - 1)


Claim = Annotated[
    CellClaim | ExtremeClaim | CountClaim | FilterClaim,
    Field(discriminator="kind"),
]

ClaimAdapter = TypeAdapter(Claim)


class ExplanationDraft(_ClaimModel):
    """The complete model output for one explanation: references only."""

    claims: list[Claim] = Field(min_length=1, max_length=MAX_CLAIMS)


class RenderedExplanation(BaseModel):
    """An application-rendered explanation of one verified analysis result."""

    model_config = ConfigDict(extra="forbid", strict=True)

    #: MANDATORY STEP 9 ACCEPTANCE CRITERION: the renderer must bound every
    #: rendered statement and the complete final explanation so that valid
    #: worst-case claims (for example, long string result values or labels)
    #: can never make this limit fail at runtime.
    text: str = Field(min_length=1, max_length=MAX_EXPLANATION_TEXT_CHARS)
    source: ExplanationSource
    verified: bool
    #: The validated model claims the text was rendered from. It is empty for
    #: a deterministic fallback, which uses no model claim.
    claims: list[Claim] = Field(max_length=MAX_CLAIMS)

    @field_validator("text")
    @classmethod
    def require_non_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("explanation text must not be blank")
        return value

    @model_validator(mode="after")
    def check_verification_and_claims(self) -> RenderedExplanation:
        # Only values read from the verified AnalysisResult are ever rendered,
        # so an unverified explanation cannot be represented.
        if not self.verified:
            raise ValueError("a rendered explanation is always verified")
        model_selected = self.source == "ai_assisted"
        if model_selected != bool(self.claims):
            raise ValueError(
                "ai_assisted explanations require validated claims and "
                "deterministic fallbacks must not carry claims"
            )
        return self


__all__ = [
    "MAX_CLAIMS",
    "MAX_EXPLANATION_TEXT_CHARS",
    "MAX_RESULT_COLUMN_CHARS",
    "CellClaim",
    "Claim",
    "ClaimAdapter",
    "CountClaim",
    "CountField",
    "ExplanationDraft",
    "ExplanationSource",
    "ExtremeClaim",
    "FilterClaim",
    "RenderedExplanation",
    "ResultColumnName",
]
