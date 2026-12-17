"""Validate curated sample guidance for a specific dataset.

The sample catalog is pure data; this module is the small frontend adapter that
asks the backend to validate each guided question's plan against the active
dataset before the Analyst page exposes it. A derived preparation version can
inherit the sample's questions only when those plans still fit its schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from frontend import samples as samples_module
from frontend.api_client import ApiClient, AnalysisPlanValidation
from frontend.errors import FrontendError

PlanValidator = Callable[[dict[str, Any]], AnalysisPlanValidation]


@dataclass(frozen=True, slots=True)
class SampleGuidance:
    """Which guided questions are safe to show for one dataset."""

    dataset_id: str
    sample_id: str | None
    question_texts: tuple[str, ...]
    total_questions: int
    notice: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return the session-state-safe representation."""

        return {
            "dataset_id": self.dataset_id,
            "sample_id": self.sample_id,
            "question_texts": list(self.question_texts),
            "total_questions": self.total_questions,
            "notice": self.notice,
        }


def compatible_questions(
    sample: samples_module.SampleDataset,
    validate: PlanValidator,
) -> tuple[samples_module.SampleQuestion, ...]:
    """Return only the sample questions whose plans the validator accepts."""

    compatible: list[samples_module.SampleQuestion] = []
    for question in sample.questions:
        if validate(question.plan_payload()).valid:
            compatible.append(question)
    return tuple(compatible)


def resolve(
    client: ApiClient,
    dataset_id: str,
    sample_id: str,
) -> SampleGuidance:
    """Resolve guidance for ``dataset_id`` through backend plan validation."""

    sample = samples_module.get_sample(sample_id)
    if sample is None:
        return SampleGuidance(
            dataset_id=dataset_id,
            sample_id=None,
            question_texts=(),
            total_questions=0,
            notice="The original sample definition is no longer available.",
        )

    valid: list[str] = []
    unchecked = 0
    for question in sample.questions:
        try:
            verdict = client.validate_analysis_plan(dataset_id, question.plan_payload())
        except FrontendError:
            unchecked += 1
            continue
        if verdict.valid:
            valid.append(question.text)

    texts = tuple(valid)
    if not texts:
        notice = (
            "The guided questions for this sample do not match the active "
            "version, so sample guidance was cleared."
            if unchecked == 0
            else "Guided questions could not be checked for this version, so "
            "sample guidance was cleared."
        )
        return SampleGuidance(
            dataset_id=dataset_id,
            sample_id=None,
            question_texts=(),
            total_questions=len(sample.questions),
            notice=notice,
        )

    notice = None
    if unchecked:
        notice = "Some guided questions could not be checked and were hidden."
    elif len(texts) < len(sample.questions):
        notice = (
            f"Showing {len(texts)} of {len(sample.questions)} guided questions "
            "that still match this version."
        )
    return SampleGuidance(
        dataset_id=dataset_id,
        sample_id=sample.sample_id,
        question_texts=texts,
        total_questions=len(sample.questions),
        notice=notice,
    )


__all__ = ["SampleGuidance", "compatible_questions", "resolve"]
