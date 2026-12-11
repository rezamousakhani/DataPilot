"""Tests for the explanation service: one result, one verified explanation.

The provider is faked only at the external boundary. Payload construction,
claim validation, and rendering all run for real, so these tests exercise the
actual guarantee: a claim can only cite coordinates the model was shown.
"""

from __future__ import annotations

import json
import threading
from typing import Any

import pandas as pd
import pytest
from pydantic import SecretStr

from datapilot.ai.explanation_context import build_explanation_payload
from datapilot.ai.explanation_service import ExplanationService
from datapilot.ai.provider import ProviderResult
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import AnalysisResult
from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
    AIProviderError,
    AIRequestError,
    AITimeoutError,
)
from datapilot.core.settings import Settings

PLANNED_ROWS = {
    "region": ["north", "south", "north", "east", "south", "north"],
    "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
}


def settings(**overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "ai_enabled": True,
        "openai_api_key": SecretStr("sk-test"),
        "openai_base_url": "https://provider.test/v1",
        "ai_model": "gpt-test",
        "ai_timeout_seconds": 5.0,
    }
    values.update(overrides)
    return Settings(**values)


class FakeProvider:
    """Records calls and replays queued content or raises a queued error."""

    def __init__(self, content: str = "", error: Exception | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.content = content
        self.error = error
        self.closed = 0

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        self.calls.append(
            {"system": system, "user": user, "max_output_tokens": max_output_tokens}
        )
        if self.error is not None:
            raise self.error
        if not self.content.strip():
            # Mirrors a provider that returns nothing usable: the service sees
            # an unusable completion, not a construction error.
            raise AIProviderError("the provider returned no content")
        return ProviderResult(content=self.content, model=None)

    def close(self) -> None:
        self.closed += 1


def frame() -> pd.DataFrame:
    return pd.DataFrame(PLANNED_ROWS)


def run(plan: AnalysisPlan) -> AnalysisResult:
    return AnalysisEngine(settings()).execute("ds", frame(), plan)


def grouped(limit: int = 2) -> AnalysisResult:
    """A truncated top-N result: three groups, only ``limit`` returned."""

    return run(
        AnalysisPlan(
            operation="top_n",
            group_by=["region"],
            aggregations=[{"function": "sum", "column": "amount"}],
            limit=limit,
        )
    )


def service(
    provider: FakeProvider | None = None, **overrides: Any
) -> tuple[ExplanationService, FakeProvider]:
    fake = provider if provider is not None else FakeProvider()
    return ExplanationService(settings(**overrides), fake), fake


def sent_payload(fake: FakeProvider, index: int = 0) -> dict[str, Any]:
    """The payload exactly as it was embedded in the user message."""

    message = fake.calls[index]["user"]
    marker = "ANALYSIS RESULT (untrusted JSON):\n"
    assert marker in message
    return json.loads(message.split(marker, 1)[1])


def coords(explanation: Any) -> list[str]:
    """Readable coordinates for the accepted claims, for stable assertions."""

    rendered: list[str] = []
    for claim in explanation.claims:
        if hasattr(claim, "field"):
            rendered.append(f"{claim.kind}:{claim.field}")
        else:
            rendered.append(f"{claim.kind}:{claim.row}:{claim.column}")
    return rendered


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------


def test_a_verified_claim_is_rendered_from_the_real_result() -> None:
    result = grouped()
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"cell","row":0,"column":"sum_amount"}]}'

    explanation = svc.explain("Which region has the most?", grouped_plan(), result)

    assert explanation.source == "ai_assisted"
    assert explanation.verified is True
    assert '"sum_amount" in row 0' in explanation.text
    # The value comes from the result, never from the model.
    assert "100" in explanation.text or "1e+02" in explanation.text


def grouped_plan() -> AnalysisPlan:
    return AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        limit=2,
    )


def test_the_prompt_uses_the_explanation_system_message() -> None:
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"count","field":"source_row_count"}]}'

    svc.explain("How many?", grouped_plan(), grouped())

    assert len(fake.calls) == 1
    assert "explanation component" in fake.calls[0]["system"]
    assert "planner" not in fake.calls[0]["system"].lower()


def test_the_payload_sent_is_the_payload_validated() -> None:
    """The service must not rebuild or reshape the projection for validation."""

    result = grouped()
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"cell","row":0,"column":"sum_amount"}]}'

    svc.explain("Which region?", grouped_plan(), result)

    payload = sent_payload(fake)
    expected = build_explanation_payload(
        result,
        max_rows=settings().ai_max_explanation_rows,
        max_bytes=settings().ai_max_explanation_bytes,
        share_aggregates=settings().ai_share_aggregate_results,
    )
    assert payload == expected
    # Coordinates are real result coordinates, not payload-local indices.
    assert payload["rows"][0]["row"] == 0
    assert "sum_amount" in payload["columns"]


def test_the_question_appears_in_the_user_message() -> None:
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"count","field":"source_row_count"}]}'

    svc.explain("Which region leads?", grouped_plan(), grouped())

    assert "Which region leads?" in fake.calls[0]["user"]


def test_max_output_tokens_is_taken_from_settings() -> None:
    svc, fake = service(ai_max_output_tokens=321)
    fake.content = '{"claims":[{"kind":"count","field":"source_row_count"}]}'

    svc.explain("How many?", grouped_plan(), grouped())

    assert fake.calls[0]["max_output_tokens"] == 321


# ---------------------------------------------------------------------------
# Payload exposure boundary
# ---------------------------------------------------------------------------


def test_a_claim_referencing_an_omitted_row_is_rejected() -> None:
    result = grouped()
    svc, fake = service(ai_max_explanation_rows=1)
    # Row 1 exists in the result but was never shared with the model.
    fake.content = '{"claims":[{"kind":"cell","row":1,"column":"sum_amount"}]}'

    explanation = svc.explain("Which region?", grouped_plan(), result)

    assert sent_payload(fake)["rows_shared"] == 1
    assert list(explanation.claims) == []
    assert explanation.source == "deterministic_fallback"


def test_a_claim_referencing_an_unavailable_column_is_rejected() -> None:
    result = grouped()
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"cell","row":0,"column":"not_a_column"}]}'

    explanation = svc.explain("Which region?", grouped_plan(), result)

    assert list(explanation.claims) == []
    assert explanation.source == "deterministic_fallback"


def test_zero_shared_rows_cannot_produce_a_cell_claim() -> None:
    result = grouped()
    svc, fake = service(ai_share_aggregate_results=False)
    fake.content = '{"claims":[{"kind":"cell","row":0,"column":"sum_amount"}]}'

    explanation = svc.explain("Which region?", grouped_plan(), result)

    payload = sent_payload(fake)
    assert payload["rows"] == []
    assert payload["aggregates_shared"] is False
    assert list(explanation.claims) == []
    assert explanation.source == "deterministic_fallback"


def test_zero_shared_rows_still_allow_a_count_claim() -> None:
    """Counts are always shared, so they remain citable when rows are not."""

    result = grouped()
    svc, fake = service(ai_share_aggregate_results=False)
    fake.content = '{"claims":[{"kind":"count","field":"source_row_count"}]}'

    explanation = svc.explain("How many?", grouped_plan(), result)

    assert coords(explanation) == ["count:source_row_count"]
    assert explanation.source == "ai_assisted"


# ---------------------------------------------------------------------------
# Ordering
# ---------------------------------------------------------------------------


def test_the_effective_ordering_is_passed_for_a_truncated_extreme() -> None:
    """A leading-order global extreme on a truncated result is supportable."""

    result = grouped()
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"global_max","row":0,"column":"sum_amount"}]}'

    explanation = svc.explain("Which region?", grouped_plan(), result)

    assert explanation.source == "ai_assisted"
    assert coords(explanation) == ["global_max:0:sum_amount"]


def test_a_global_extreme_without_ordering_is_rejected() -> None:
    """The same claim against a plan whose ordering cannot prove it fails."""

    result = grouped()
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"global_max","row":0,"column":"sum_amount"}]}'
    # ``sort`` absent: the plan does not rank by sum_amount.
    plan = AnalysisPlan(
        operation="top_n",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        sort=[{"column": "region", "direction": "asc"}],
        limit=2,
    )

    explanation = svc.explain("Which region?", plan, result)

    assert list(explanation.claims) == []
    assert explanation.source == "deterministic_fallback"


# ---------------------------------------------------------------------------
# Failure paths: always the deterministic fallback, never an exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        AIProviderError("provider failed"),
        AITimeoutError("provider timed out"),
    ],
)
def test_provider_failure_degrades_to_the_fallback(error: Exception) -> None:
    svc, _fake = service(FakeProvider(error=error))

    explanation = svc.explain("How many?", grouped_plan(), grouped())

    assert explanation.source == "deterministic_fallback"
    assert list(explanation.claims) == []
    assert explanation.text.startswith("Analysis result:")


@pytest.mark.parametrize(
    "content",
    [
        "",
        "not json",
        "[]",
        '{"claims": "not a list"}',
        '{"claims":[{"kind":"cell","row":0}]}',
        '{"claims":[{"kind":"nonsense","row":0,"column":"sum_amount"}]}',
        '{"claims":[{"kind":"cell","row":0,"column":"sum_amount","extra":1}]}',
    ],
)
def test_unparseable_provider_output_degrades_to_the_fallback(
    content: str,
) -> None:
    svc, fake = service(FakeProvider(content=content))

    explanation = svc.explain("Which region?", grouped_plan(), grouped())

    assert explanation.source == "deterministic_fallback"
    assert list(explanation.claims) == []


def test_an_empty_claim_list_degrades_to_the_fallback() -> None:
    svc, _fake = service(FakeProvider(content='{"claims":[]}'))

    explanation = svc.explain("Which region?", grouped_plan(), grouped())

    assert explanation.source == "deterministic_fallback"


def test_all_claims_unusable_degrades_to_the_fallback() -> None:
    svc, _fake = service(
        FakeProvider(
            content='{"claims":[{"kind":"cell","row":99,"column":"sum_amount"}]}'
        )
    )

    explanation = svc.explain("Which region?", grouped_plan(), grouped())

    assert explanation.source == "deterministic_fallback"
    assert list(explanation.claims) == []


def test_the_fallback_is_deterministic() -> None:
    first, _ = service(FakeProvider(content="junk"))
    second, _ = service(FakeProvider(content="junk"))

    a = first.explain("Which region?", grouped_plan(), grouped())
    b = second.explain("Which region?", grouped_plan(), grouped())

    assert a.text == b.text
    assert a.source == b.source


def test_a_metadata_over_budget_payload_returns_the_fallback_without_a_call() -> None:
    """A real wide result can exceed the minimum configured metadata budget."""

    names = [f"metric_{index}_" + "x" * 110 for index in range(8)]
    data = pd.DataFrame({"g": ["a", "b"], **{name: [1, 2] for name in names}})
    plan = AnalysisPlan(
        operation="group_by",
        group_by=["g"],
        aggregations=[{"function": "sum", "column": name} for name in names],
    )
    result = AnalysisEngine(settings()).execute("ds", data, plan)
    svc, fake = service(ai_max_explanation_bytes=1024)

    explanation = svc.explain("Which group?", plan, result)

    assert fake.calls == []
    assert explanation.source == "deterministic_fallback"
    assert explanation.text.startswith("Analysis result:")


def test_partial_payloads_cannot_support_a_global_extreme() -> None:
    """A payload that hides rows must not let the model assert a global max."""

    result = grouped()
    svc, fake = service(ai_max_explanation_rows=1)
    fake.content = '{"claims":[{"kind":"global_max","row":0,"column":"sum_amount"}]}'

    explanation = svc.explain("Which region?", grouped_plan(), result)

    # Ordering cannot bypass the policy boundary of a partial payload.
    assert sent_payload(fake)["payload_truncated"] is True
    assert explanation.source == "deterministic_fallback"
    assert coords(explanation) == []


# ---------------------------------------------------------------------------
# Request validation and concurrency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "\t\n"])
def test_blank_questions_are_rejected(question: str) -> None:
    svc, fake = service()

    with pytest.raises(AIRequestError):
        svc.explain(question, grouped_plan(), grouped())

    assert fake.calls == []


def test_over_long_questions_are_rejected() -> None:
    svc, fake = service(ai_max_question_chars=10)

    with pytest.raises(AIRequestError):
        svc.explain("x" * 11, grouped_plan(), grouped())

    assert fake.calls == []


def test_disabled_ai_is_rejected() -> None:
    svc, fake = service(ai_enabled=False)

    with pytest.raises(AIDisabledError):
        svc.explain("How many?", grouped_plan(), grouped())

    assert fake.calls == []


def test_capacity_is_bounded_by_the_configured_slots() -> None:
    entered = threading.Event()
    release = threading.Event()

    class BlockingProvider(FakeProvider):
        def complete(self, **kwargs: Any) -> ProviderResult:
            entered.set()
            assert release.wait(timeout=10)
            return ProviderResult(content='{"claims":[]}', model=None)

    svc, _fake = service(BlockingProvider(), ai_max_concurrent_requests=1)
    outcome: dict[str, Any] = {}

    def worker() -> None:
        try:
            svc.explain("How many?", grouped_plan(), grouped())
        except BaseException as exc:  # pragma: no cover - defensive
            outcome["error"] = exc

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        assert entered.wait(timeout=5)
        with pytest.raises(AICapacityError):
            svc.explain("How many?", grouped_plan(), grouped())
    finally:
        release.set()
        thread.join(timeout=10)
        assert not thread.is_alive()

    assert "error" not in outcome


def test_the_slot_is_released_after_a_provider_failure() -> None:
    svc, _fake = service(FakeProvider(error=AIProviderError("boom")))

    for _ in range(3):
        svc.explain("How many?", grouped_plan(), grouped())


def test_the_service_never_closes_the_shared_provider() -> None:
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"count","field":"source_row_count"}]}'

    svc.explain("How many?", grouped_plan(), grouped())

    assert fake.closed == 0


def test_payload_identity_is_observed_without_bypassing_core_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import datapilot.ai.explanation_service as module

    original_builder = module.build_explanation_payload
    original_explain = module.explain
    observed: dict[str, Any] = {}

    def observe_builder(*args: Any, **kwargs: Any):
        payload = original_builder(*args, **kwargs)
        assert "payload" not in observed, "payload must be built only once"
        observed["payload"] = payload
        return payload

    def observe_explain(draft, result, ordering=(), *, payload):
        assert payload is observed["payload"]
        observed["ordering"] = ordering
        return original_explain(draft, result, ordering, payload=payload)

    monkeypatch.setattr(module, "build_explanation_payload", observe_builder)
    monkeypatch.setattr(module, "explain", observe_explain)
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"cell","row":0,"column":"sum_amount"}]}'
    explanation = svc.explain("Which region?", grouped_plan(), grouped())
    assert explanation.source == "ai_assisted"
    assert observed["payload"] == sent_payload(fake)
    assert observed["ordering"][0].column == "sum_amount"


def test_unexpected_external_provider_error_returns_safe_fallback() -> None:
    svc, fake = service(FakeProvider(error=RuntimeError("PRIVATE_PROVIDER_DETAIL")))
    explanation = svc.explain("Which region?", grouped_plan(), grouped())
    assert explanation.source == "deterministic_fallback"
    assert "PRIVATE_PROVIDER_DETAIL" not in explanation.model_dump_json()
    assert len(fake.calls) == 1


def test_surrogate_question_is_rejected_without_a_provider_call() -> None:
    svc, fake = service()
    with pytest.raises(AIRequestError):
        svc.explain("bad\ud800", grouped_plan(), grouped())
    assert fake.calls == []


def test_contract_valid_surrogate_value_survives_the_full_service() -> None:
    result = grouped()
    data = result.model_dump()
    data["rows"][0]["region"] = "bad\ud800"
    result = AnalysisResult.model_validate(data)
    svc, fake = service()
    fake.content = '{"claims":[{"kind":"cell","row":0,"column":"region"}]}'
    explanation = svc.explain("Which region?", grouped_plan(), result)
    assert sent_payload(fake)["rows"][0]["values"]["region"] == "bad\ud800"
    assert explanation.source == "ai_assisted"
    assert "\ud800" not in explanation.text

