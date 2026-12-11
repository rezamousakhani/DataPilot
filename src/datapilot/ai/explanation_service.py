"""Explanation service: one computed result, one verified explanation.

The service is deliberately narrow. It projects an
:class:`~datapilot.analysis.results.AnalysisResult` into a bounded payload, asks
the provider once for a strict :class:`~datapilot.schemas.explanation.ExplanationDraft`,
and hands that draft to :func:`~datapilot.ai.explanation.explain` together with
*the same payload object* it sent to the model.

Two properties are load-bearing:

* **The payload is the boundary.** Validation receives the identical mapping the
  provider received, so a claim cannot cite a row or column the model never saw.
  The payload is never rebuilt for validation.
* **Failure degrades, it does not fail.** An explanation is a presentation layer
  over a result the caller already has, so a provider error, a malformed
  response, or unusable claims produce the deterministic fallback rather than an
  error. The fallback is still truthful: it describes the result using verified
  counts only.

The service never executes a query, never calculates a statistic, never retries,
and never logs content. It must stay independent of FastAPI, Streamlit, HTTP
clients, DuckDB, analysis execution, and dataset storage.
"""

from __future__ import annotations

import threading

from pydantic import ValidationError

from datapilot.ai.explanation import explain, render_fallback
from datapilot.ai.explanation_context import build_explanation_payload
from datapilot.ai.prompts import (
    EXPLANATION_SYSTEM_PROMPT,
    build_explanation_user_message,
)
from datapilot.ai.provider import ChatProvider
from datapilot.analysis.compiler import effective_ordering
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import AnalysisResult
from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
    AIRequestError,
)
from datapilot.core.settings import Settings
from datapilot.schemas.explanation import ExplanationDraft, RenderedExplanation


class ExplanationService:
    """Render one verified analysis result as deterministic explanation text."""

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

    def explain(
        self,
        question: str,
        plan: AnalysisPlan,
        result: AnalysisResult,
    ) -> RenderedExplanation:
        """Return a verified explanation, falling back when the model cannot help.

        The plan is needed only for its effective ordering, which decides whether
        a truncated global-extreme claim is supportable.
        """

        if not self._settings.ai_enabled:
            raise AIDisabledError("The AI explanation service is disabled.")
        self._validate_question(question)

        if not self._slots.acquire(blocking=False):
            raise AICapacityError("The AI explanation capacity has been reached.")
        try:
            return self._explain(question, plan, result)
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

    def _explain(
        self,
        question: str,
        plan: AnalysisPlan,
        result: AnalysisResult,
    ) -> RenderedExplanation:
        try:
            payload = build_explanation_payload(
                result,
                max_rows=self._settings.ai_max_explanation_rows,
                max_bytes=self._settings.ai_max_explanation_bytes,
                share_aggregates=self._settings.ai_share_aggregate_results,
            )
        except ValueError:
            # The mandatory metadata alone does not fit the configured budget, so
            # there is no honest payload to send. Describe the result instead.
            return render_fallback(result)

        try:
            user_message = build_explanation_user_message(
                question,
                payload,
                max_question_chars=self._settings.ai_max_question_chars,
            )
        except ValueError:
            raise AIRequestError("The question is invalid.") from None

        try:
            completion = self._provider.complete(
                system=EXPLANATION_SYSTEM_PROMPT,
                user=user_message,
                max_output_tokens=self._settings.ai_max_output_tokens,
            )
        except Exception:
            # The external provider boundary may fail unexpectedly as well as
            # with a mapped error. Never expose its exception or lose the result.
            return render_fallback(result)

        try:
            draft = ExplanationDraft.model_validate_json(completion.content)
        except ValidationError:
            return render_fallback(result)

        # ``payload`` is passed unchanged: the model is held to exactly the
        # coordinates it was shown, and every value is still read from ``result``.
        return explain(
            draft,
            result,
            effective_ordering(plan),
            payload=payload,
        )


__all__ = ["ExplanationService"]
