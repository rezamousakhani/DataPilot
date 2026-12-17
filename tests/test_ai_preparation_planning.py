"""Strict AI preparation planning service tests."""

from __future__ import annotations

import json

import pandas as pd
import pytest
from pydantic import SecretStr

import datapilot.ai.preparation_planning as planning_module
from datapilot.ai.preparation_planning import PreparationPlanningService
from datapilot.ai.prompts import PREPARATION_PLANNING_SYSTEM_PROMPT
from datapilot.ai.provider import ProviderResult
from datapilot.core.errors import (
    AIRequestError,
    AIResponseError,
    AIUnusablePlanError,
)
from datapilot.core.settings import Settings
from datapilot.preparation.plan import PreparationPlan
from datapilot.schemas.assistant import UnsupportedEnvelope
from datapilot.schemas.preparation_planning import PlannedPreparationEnvelope

VALID = json.dumps(
    {
        "status": "planned",
        "plan": {
            "version": 1,
            "operations": [{"kind": "drop_duplicates", "columns": None}],
        },
    }
)


class _FakeProvider:
    def __init__(self, content: str = VALID) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        self.calls.append({"system": system, "user": user})
        return ProviderResult(content=self.content, model="m")


def _settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        ai_enabled=True,
        openai_api_key=SecretStr("test-only"),
        **overrides,
    )


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"region": ["north", "south"], "amount": [1.0, 2.0]})


def _service(content: str = VALID, **overrides: object):
    provider = _FakeProvider(content)
    return PreparationPlanningService(_settings(**overrides), provider), provider


def test_valid_preparation_plan_is_validated_against_the_dataset() -> None:
    service, provider = _service()

    envelope = service.plan(_frame(), "Remove duplicate rows")

    assert isinstance(envelope, PlannedPreparationEnvelope)
    assert envelope.plan.operations[0].kind == "drop_duplicates"
    assert provider.calls[0]["system"] == PREPARATION_PLANNING_SYSTEM_PROMPT
    assert "drop_duplicates" in PREPARATION_PLANNING_SYSTEM_PROMPT
    assert "Remove duplicate rows" in str(provider.calls[0]["user"])


def test_unsupported_response_is_returned_without_validation() -> None:
    service, _ = _service(
        json.dumps({"status": "unsupported", "reason_code": "ambiguous_question"})
    )

    envelope = service.plan(_frame(), "Do something vague")

    assert isinstance(envelope, UnsupportedEnvelope)
    assert envelope.reason_code == "ambiguous_question"


def test_invalid_dataset_plan_is_rejected_before_return() -> None:
    service, _ = _service(
        json.dumps(
            {
                "status": "planned",
                "plan": {
                    "version": 1,
                    "operations": [
                        {"kind": "drop_duplicates", "columns": ["missing"]}
                    ],
                },
            }
        )
    )

    with pytest.raises(AIUnusablePlanError):
        service.plan(_frame(), "Deduplicate by missing column")


def test_extra_or_unknown_plan_fields_are_rejected_by_the_envelope() -> None:
    service, _ = _service(
        json.dumps(
            {
                "status": "planned",
                "plan": {
                    "version": 1,
                    "operations": [{"kind": "drop_duplicates", "sql": "SELECT 1"}],
                },
            }
        )
    )

    with pytest.raises(AIResponseError):
        service.plan(_frame(), "Remove duplicates")


def test_current_plan_is_included_as_an_untrusted_draft() -> None:
    service, provider = _service()
    current = PreparationPlan(
        operations=[{"kind": "drop_duplicates", "columns": ["region"]}]
    )

    service.plan(_frame(), "Also trim region", current_plan=current)

    user = str(provider.calls[0]["user"])
    assert "CURRENT PLAN DRAFT (untrusted JSON; not yet applied):" in user
    assert "drop_duplicates" in user
    assert "region" in user


def test_overlong_question_is_rejected_before_a_provider_call() -> None:
    service, provider = _service(ai_max_question_chars=10)

    with pytest.raises(AIRequestError):
        service.plan(_frame(), "x" * 11)

    assert provider.calls == []


def test_service_never_executes_or_applies_a_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def explode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("AI planning must not execute a plan")

    monkeypatch.setattr(planning_module, "validate_plan", lambda *_a, **_k: ())
    monkeypatch.setattr("datapilot.preparation.execute_plan", explode)
    service, _ = _service()

    envelope = service.plan(_frame(), "Remove duplicate rows")

    assert isinstance(envelope, PlannedPreparationEnvelope)
