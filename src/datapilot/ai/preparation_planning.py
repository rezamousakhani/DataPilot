"""Planning service for AI-assisted data preparation.

The service converts one natural-language request into a strict, dataset-valid
:class:`PreparationPlan`. It never executes or applies a plan: the deterministic
preview and Apply endpoints remain the only paths that touch data.
"""

from __future__ import annotations

import threading

import pandas as pd
from pydantic import ValidationError

from datapilot.ai.context import build_dataset_context
from datapilot.ai.prompts import (
    PREPARATION_PLANNING_SYSTEM_PROMPT,
    build_preparation_planning_user_message,
)
from datapilot.ai.provider import ChatProvider
from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
    AIPlanningError,
    AIRequestError,
    AIResponseError,
    AIUnusablePlanError,
    InvalidPreparationPlanError,
)
from datapilot.core.settings import Settings
from datapilot.data.profiling import describe_columns, profile_dataset
from datapilot.preparation.plan import PreparationPlan
from datapilot.preparation.validation import validate_plan
from datapilot.schemas.preparation_planning import (
    PreparationPlanEnvelopeAdapter,
    PlannedPreparationEnvelope,
)
from datapilot.schemas.assistant import UnsupportedEnvelope


class PreparationPlanningService:
    """Convert one request into a dataset-validated PreparationPlan or refusal."""

    def __init__(
        self,
        settings: Settings,
        provider: ChatProvider,
        *,
        slots: threading.BoundedSemaphore | None = None,
    ) -> None:
        self._settings = settings
        self._provider = provider
        self._slots = slots if slots is not None else threading.BoundedSemaphore(
            settings.ai_max_concurrent_requests
        )

    def plan(
        self,
        frame: pd.DataFrame,
        question: str,
        *,
        current_plan: PreparationPlan | None = None,
    ) -> PlannedPreparationEnvelope | UnsupportedEnvelope:
        """Return a dataset-validated plan envelope or an explicit refusal."""

        if not self._settings.ai_enabled:
            raise AIDisabledError("The AI planning service is disabled.")
        self._validate_question(question)

        if not self._slots.acquire(blocking=False):
            raise AICapacityError("The AI planning capacity has been reached.")
        try:
            return self._plan(frame, question, current_plan)
        finally:
            self._slots.release()

    def _validate_question(self, question: str) -> None:
        if not isinstance(question, str) or not question.strip():
            raise AIRequestError("The question is invalid.")
        if len(question) > self._settings.ai_max_question_chars:
            raise AIRequestError("The question is invalid.")
        try:
            question.encode("utf-8")
        except UnicodeError:
            raise AIRequestError("The question is invalid.") from None

    def _plan(
        self,
        frame: pd.DataFrame,
        question: str,
        current_plan: PreparationPlan | None,
    ) -> PlannedPreparationEnvelope | UnsupportedEnvelope:
        try:
            columns = describe_columns(frame)
            profile = profile_dataset(frame)
            context = build_dataset_context(
                profile,
                columns,
                max_bytes=self._settings.ai_max_context_bytes,
                min_rows_for_numeric_stats=(
                    self._settings.ai_min_rows_for_numeric_stats
                ),
            )
        except ValueError:
            raise AIPlanningError(
                "The dataset context could not be prepared."
            ) from None

        try:
            user_message = build_preparation_planning_user_message(
                question,
                context,
                max_question_chars=self._settings.ai_max_question_chars,
                current_plan=current_plan,
            )
        except ValueError:
            raise AIRequestError("The question is invalid.") from None

        result = self._provider.complete(
            system=PREPARATION_PLANNING_SYSTEM_PROMPT,
            user=user_message,
            max_output_tokens=self._settings.ai_max_output_tokens,
        )

        try:
            envelope = PreparationPlanEnvelopeAdapter.validate_json(result.content)
        except ValidationError:
            raise AIResponseError(
                "The AI planning response was invalid."
            ) from None

        if isinstance(envelope, UnsupportedEnvelope):
            return envelope

        try:
            validate_plan(envelope.plan, columns)
        except InvalidPreparationPlanError:
            raise AIUnusablePlanError(
                "The generated preparation plan is not valid for this dataset."
            ) from None

        return envelope


__all__ = ["PreparationPlanningService"]
