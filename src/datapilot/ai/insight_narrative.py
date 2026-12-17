"""Optional AI narrative over verified deterministic insights.

The service receives only the already-computed :class:`DatasetInsightsResponse`.
It projects an allowlisted, byte-bounded payload to the provider and validates
the strict response: ids must exist, text is bounded, forbidden causal/
predictive/significance claims are rejected, and every numeric token must
already appear in the verified payload. Any failure degrades to a deterministic
fallback narrative; it never invents or modifies evidence.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Mapping
from typing import Any

from pydantic import ValidationError

from datapilot.ai.context import serialize_context
from datapilot.ai.prompts import (
    INSIGHT_NARRATIVE_SYSTEM_PROMPT,
    build_insight_narrative_user_message,
)
from datapilot.ai.provider import ChatProvider
from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
)
from datapilot.core.settings import Settings
from datapilot.schemas.insights import (
    DatasetInsightsResponse,
    Insight,
    InsightNarrative,
    InsightNarrativeDraft,
    InsightNarrativeItem,
)

_NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?")
_FORBIDDEN_PATTERNS = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\bcauses?\b",
        r"\bcaused by\b",
        r"\bcausal\b",
        r"\bproves?\b",
        r"\bproven\b",
        r"\bpredict(?:s|ed|ing|ion|ions|ive)?\b",
        r"\bforecast(?:s|ed|ing)?\b",
        r"\bstatistically significant\b",
        r"\bp-value(?:s)?\b",
        r"\bsignificance test\b",
        r"\bwill (?:increase|decrease|grow|decline|drop|rise)\b",
        r"\bguarantee(?:s|d)?\b",
    )
)


def _shorten(text: str, limit: int) -> str:
    text = str(text).strip() or "—"
    if len(text) <= limit:
        return text
    if limit <= 1:
        return text[:limit]
    return text[: limit - 1] + "…"


def _insight_payload(insight: Insight) -> dict[str, Any]:
    return {
        "id": insight.id,
        "category": insight.category,
        "kind": insight.kind,
        "title": insight.title,
        "description": insight.description,
        "severity": insight.severity,
        "confidence": insight.confidence,
        "confidence_note": insight.confidence_note,
        "columns": list(insight.columns),
        "evidence": [
            {"metric": item.metric, "value": item.value, "unit": item.unit}
            for item in insight.evidence
        ],
        "sample_size": insight.sample_size,
        "scope": insight.scope,
        "detection_method": insight.detection_method,
        "suggested_action": insight.suggested_action,
    }


def build_insight_narrative_payload(
    insights: DatasetInsightsResponse,
    *,
    max_bytes: int,
) -> tuple[dict[str, Any], list[str]]:
    """Build the bounded allowlisted payload sent to the narrative provider."""

    if (
        not isinstance(max_bytes, int)
        or isinstance(max_bytes, bool)
        or max_bytes <= 0
    ):
        raise ValueError("max_bytes must be a positive integer")
    items = [_insight_payload(insight) for insight in insights.insights]
    base: dict[str, Any] = {
        "dataset": {
            "row_count": insights.row_count,
            "column_count": insights.column_count,
        },
        "limitations": list(insights.limitations)[:12],
    }
    for count in range(len(items), 0, -1):
        payload = {
            "dataset": base["dataset"],
            "limitations": base["limitations"],
            "insights": items[:count],
        }
        if len(serialize_context(payload).encode("utf-8")) <= max_bytes:
            return payload, [item["id"] for item in items[:count]]
    raise ValueError("insight narrative payload cannot fit the configured byte limit")


def _collect_allowed_numbers(
    value: object,
    *,
    skip_keys: frozenset[str] = frozenset({"id", "insight_id"}),
) -> set[str]:
    allowed: set[str] = set()

    def add_number(number: float | int) -> None:
        if isinstance(number, bool):
            return
        text = str(number)
        allowed.add(text)
        if isinstance(number, float) and number.is_integer():
            allowed.add(str(int(number)))
        if isinstance(number, int):
            allowed.add(f"{number}.0")

    def walk(item: object) -> None:
        if isinstance(item, bool) or item is None:
            return
        if isinstance(item, (int, float)):
            add_number(item)
            return
        if isinstance(item, str):
            for token in _NUMBER_PATTERN.findall(item):
                allowed.add(token)
            return
        if isinstance(item, Mapping):
            for key, nested in item.items():
                if key in skip_keys:
                    continue
                walk(nested)
            return
        if isinstance(item, (list, tuple)):
            for nested in item:
                walk(nested)

    walk(value)
    return allowed


def _text_is_safe(text: str, allowed_numbers: set[str]) -> bool:
    if not text.strip():
        return False
    for pattern in _FORBIDDEN_PATTERNS:
        if pattern.search(text):
            return False
    for token in _NUMBER_PATTERN.findall(text):
        if token not in allowed_numbers:
            return False
    return True


def deterministic_fallback_narrative(
    insights: DatasetInsightsResponse,
) -> InsightNarrative:
    """Describe the verified insights without any provider call."""

    count = len(insights.insights)
    if count == 0:
        return InsightNarrative(
            headline="No strong insights detected",
            overview=(
                "The deterministic insights engine did not find a finding above "
                "its reporting thresholds for this dataset. Review the data "
                "quality and limitations before drawing conclusions."
            ),
            insights=[],
            follow_up_questions=[],
            source="deterministic_fallback",
            verified=True,
        )
    categories = sorted({insight.category for insight in insights.insights})
    overview = (
        f"{count} deterministic insight(s) were found across "
        f"{len(categories)} category(ies): {', '.join(categories)}. "
        "These findings are descriptive and should be reviewed alongside their "
        "evidence and limitations."
    )
    items = [
        InsightNarrativeItem(
            insight_id=insight.id,
            explanation=_shorten(insight.description, 700),
            suggested_action=_shorten(insight.suggested_action, 300),
        )
        for insight in insights.insights
    ]
    questions = [
        _shorten(f"Can we investigate further: {insight.title}?", 240)
        for insight in insights.insights[:3]
    ]
    return InsightNarrative(
        headline=_shorten("Automatic insights for this dataset", 240),
        overview=_shorten(overview, 1200),
        insights=items,
        follow_up_questions=questions,
        source="deterministic_fallback",
        verified=True,
    )


def _render_draft(
    draft: InsightNarrativeDraft,
    payload: Mapping[str, Any],
    allowed_ids: list[str],
    insights: DatasetInsightsResponse,
) -> InsightNarrative | None:
    if insights.insights and not draft.insights:
        return None
    allowed_id_set = set(allowed_ids)
    seen_ids: set[str] = set()
    for item in draft.insights:
        if item.insight_id not in allowed_id_set or item.insight_id in seen_ids:
            return None
        seen_ids.add(item.insight_id)
    allowed_numbers = _collect_allowed_numbers(payload)
    texts = [draft.headline, draft.overview]
    for item in draft.insights:
        texts.append(item.explanation)
        if item.suggested_action is not None:
            texts.append(item.suggested_action)
    texts.extend(draft.follow_up_questions)
    if any(not _text_is_safe(text, allowed_numbers) for text in texts):
        return None
    return InsightNarrative(
        headline=draft.headline,
        overview=draft.overview,
        insights=list(draft.insights),
        follow_up_questions=list(draft.follow_up_questions),
        source="ai_assisted",
        verified=True,
    )


class InsightNarrativeService:
    """Generate a validated narrative over verified insights, or fall back."""

    def __init__(
        self,
        settings: Settings,
        provider: ChatProvider,
        *,
        slots: threading.BoundedSemaphore | None = None,
    ) -> None:
        self._settings = settings
        self._provider = provider
        self._slots = (
            slots
            if slots is not None
            else threading.BoundedSemaphore(settings.ai_max_concurrent_requests)
        )

    def narrate(self, insights: DatasetInsightsResponse) -> InsightNarrative:
        if not self._settings.ai_enabled:
            raise AIDisabledError("The AI narrative service is disabled.")
        if not insights.insights:
            return deterministic_fallback_narrative(insights)
        if not self._slots.acquire(blocking=False):
            raise AICapacityError("The AI narrative capacity has been reached.")
        try:
            return self._narrate(insights)
        finally:
            self._slots.release()

    def _narrate(self, insights: DatasetInsightsResponse) -> InsightNarrative:
        try:
            payload, allowed_ids = build_insight_narrative_payload(
                insights,
                max_bytes=self._settings.ai_insight_narrative_bytes,
            )
        except ValueError:
            return deterministic_fallback_narrative(insights)

        try:
            user_message = build_insight_narrative_user_message(
                payload,
                max_bytes=self._settings.ai_insight_narrative_bytes,
            )
        except ValueError:
            return deterministic_fallback_narrative(insights)

        try:
            completion = self._provider.complete(
                system=INSIGHT_NARRATIVE_SYSTEM_PROMPT,
                user=user_message,
                max_output_tokens=self._settings.ai_max_output_tokens,
            )
        except Exception:
            return deterministic_fallback_narrative(insights)

        try:
            draft = InsightNarrativeDraft.model_validate_json(completion.content)
        except ValidationError:
            return deterministic_fallback_narrative(insights)

        rendered = _render_draft(draft, payload, allowed_ids, insights)
        if rendered is None:
            return deterministic_fallback_narrative(insights)
        return rendered


__all__ = [
    "InsightNarrativeService",
    "build_insight_narrative_payload",
    "deterministic_fallback_narrative",
]
