"""Planning service: question and dataset to a validated analysis plan.

The service is deliberately narrow. It prepares the allowlisted context, asks
the provider once for a strict envelope, and validates a proposed plan against
the dataset. It never executes a plan, retries, repairs, or logs content.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

import pandas as pd
from pydantic import ValidationError

from datapilot.ai.context import build_dataset_context
from datapilot.ai.conversation import (
    ConversationTurn,
    apply_sharing_policy,
    bound_turns,
)
from datapilot.ai.prompts import PLANNING_SYSTEM_PROMPT, build_planning_user_message
from datapilot.ai.provider import ChatProvider
from datapilot.analysis.pipeline import AnalysisPipeline, validate_pipeline
from datapilot.analysis.validation import validate_plan
from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
    AIPlanningError,
    AIRequestError,
    AIResponseError,
    AIUnusablePlanError,
    InvalidAnalysisPlanError,
)
from datapilot.core.settings import Settings
from datapilot.data.profiling import describe_columns, profile_dataset
from datapilot.schemas.assistant import (
    PlanEnvelopeAdapter,
    PlannedEnvelope,
    UnsupportedEnvelope,
)


class PlanningService:
    """Convert one question into a dataset-validated plan or an explicit refusal."""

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
        conversation: Sequence[ConversationTurn] | None = None,
    ) -> PlannedEnvelope | UnsupportedEnvelope:
        """Return a validated planned envelope or an unsupported outcome.

        A returned ``PlannedEnvelope`` has passed both strict envelope parsing
        and :func:`datapilot.analysis.validation.validate_plan`. The plan has
        not been executed. ``conversation`` is optional bounded prior context;
        it is normalized and pruned again here before any provider call.
        """

        if not self._settings.ai_enabled:
            raise AIDisabledError("The AI planning service is disabled.")
        self._validate_question(question)

        if not self._slots.acquire(blocking=False):
            raise AICapacityError("The AI planning capacity has been reached.")
        try:
            return self._plan(frame, question, conversation)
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
        conversation: Sequence[ConversationTurn] | None = None,
    ) -> PlannedEnvelope | UnsupportedEnvelope:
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
            projected_conversation = apply_sharing_policy(
                conversation,
                share_aggregates=self._settings.ai_share_aggregate_results,
                max_message_chars=self._settings.ai_context_max_message_chars,
            )
            bounded_conversation = bound_turns(
                projected_conversation,
                max_turns=self._settings.ai_context_max_turns,
                max_bytes=self._settings.ai_context_max_bytes,
                max_message_chars=self._settings.ai_context_max_message_chars,
            )
            prompt_conversation = (
                [
                    {"question": turn.question, "assistant": turn.assistant}
                    for turn in bounded_conversation
                ]
                if bounded_conversation
                else None
            )
            user_message = build_planning_user_message(
                question,
                context,
                max_question_chars=self._settings.ai_max_question_chars,
                conversation=prompt_conversation,
            )
        except ValueError:
            raise AIRequestError("The question is invalid.") from None

        result = self._provider.complete(
            system=PLANNING_SYSTEM_PROMPT,
            user=user_message,
            max_output_tokens=self._settings.ai_max_output_tokens,
        )

        try:
            envelope = PlanEnvelopeAdapter.validate_json(result.content)
        except ValidationError:
            raise AIResponseError(
                "The AI planning response was invalid."
            ) from None

        if isinstance(envelope, UnsupportedEnvelope):
            return envelope

        try:
            if isinstance(envelope.plan, AnalysisPipeline):
                validate_pipeline(envelope.plan, columns)
            else:
                validate_plan(envelope.plan, columns)
        except InvalidAnalysisPlanError:
            raise AIUnusablePlanError(
                "The generated plan is not valid for this dataset."
            ) from None

        return envelope
