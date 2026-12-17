"""Planning service: one provider call, strict parsing, dataset validation."""

from __future__ import annotations

import json
import threading

import pandas as pd
import pytest
from pydantic import SecretStr

import datapilot.ai.planning as planning_module
from datapilot.ai.context import build_dataset_context
from datapilot.ai.planning import PlanningService
from datapilot.ai.prompts import PLANNING_SYSTEM_PROMPT, build_planning_user_message
from datapilot.ai.provider import ProviderResult
from datapilot.analysis.pipeline import AnalysisPipeline
from datapilot.core.errors import (
    AICapacityError,
    AIDisabledError,
    AIPlanningError,
    AIProviderError,
    AIRequestError,
    AIResponseError,
    AITimeoutError,
    AIUnusablePlanError,
)
from datapilot.core.settings import Settings
from datapilot.data.profiling import describe_columns, profile_dataset
from datapilot.schemas.assistant import PlannedEnvelope, UnsupportedEnvelope

REASON_CODES = [
    "unsupported_operation",
    "ambiguous_question",
    "insufficient_dataset_context",
    "unsupported_data_type",
]


class FakeProvider:
    def __init__(self, content: str, model: str | None = None) -> None:
        self.content = content
        self.model = model
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_output_tokens: int,
    ) -> ProviderResult:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "max_output_tokens": max_output_tokens,
            }
        )
        return ProviderResult(content=self.content, model=self.model)


class RaisingProvider:
    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def complete(self, **_kwargs: object) -> ProviderResult:
        self.calls += 1
        raise self.error


class BlockingProvider:
    def __init__(self, content: str) -> None:
        self.content = content
        self.entered = threading.Event()
        self.release = threading.Event()
        self.calls = 0

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_output_tokens: int,
    ) -> ProviderResult:
        self.calls += 1
        self.entered.set()
        assert self.release.wait(5)
        return ProviderResult(content=self.content)


def _settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        ai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        **overrides,
    )


def _frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": pd.Series(["north", "south", "north"], dtype="string"),
            "amount": [10.0, 20.0, 30.0],
        }
    )


def _planned(plan: dict[str, object] | None = None) -> str:
    return json.dumps(
        {"status": "planned", "plan": plan or {"operation": "count_rows"}}
    )


def _unsupported(reason_code: str) -> str:
    return json.dumps({"status": "unsupported", "reason_code": reason_code})


def _service(content: str, **overrides: object) -> tuple[PlanningService, FakeProvider]:
    provider = FakeProvider(content)
    return PlanningService(_settings(**overrides), provider), provider


# ---------------------------------------------------------------------------
# Successful outcomes
# ---------------------------------------------------------------------------


def test_valid_planned_response_returns_a_validated_envelope() -> None:
    service, provider = _service(_planned())

    envelope = service.plan(_frame(), "How many rows?")

    assert isinstance(envelope, PlannedEnvelope)
    assert envelope.plan.operation == "count_rows"
    assert len(provider.calls) == 1


@pytest.mark.parametrize("reason_code", REASON_CODES)
def test_each_unsupported_reason_code_is_returned(reason_code: str) -> None:
    service, provider = _service(_unsupported(reason_code))

    envelope = service.plan(_frame(), "What should we do?")

    assert isinstance(envelope, UnsupportedEnvelope)
    assert envelope.reason_code == reason_code
    assert len(provider.calls) == 1


def test_unsupported_does_not_call_dataset_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    validated: list[object] = []
    monkeypatch.setattr(
        planning_module, "validate_plan", lambda *args: validated.append(args)
    )
    service, _ = _service(_unsupported("ambiguous_question"))

    service.plan(_frame(), "What should we do?")

    assert validated == []


def test_provider_receives_exact_arguments() -> None:
    frame = _frame()
    question = "How many rows?"
    service, provider = _service(_planned())

    service.plan(frame, question)

    call = provider.calls[0]
    expected_context = build_dataset_context(
        profile_dataset(frame),
        describe_columns(frame),
        max_bytes=16384,
        min_rows_for_numeric_stats=5,
    )
    assert call["system"] == PLANNING_SYSTEM_PROMPT
    assert call["user"] == build_planning_user_message(
        question, expected_context, max_question_chars=500
    )
    assert call["max_output_tokens"] == 800


def test_raw_cell_values_are_never_sent_to_the_provider() -> None:
    sentinel = "PRIVATE_CELL_SENTINEL_7f31"
    frame = pd.DataFrame(
        {"secret": pd.Series([sentinel, sentinel], dtype="string")}
    )
    service, provider = _service(_planned())

    service.plan(frame, "How many rows?")

    assert sentinel not in provider.calls[0]["user"]


def test_context_byte_limit_is_enforced() -> None:
    frame = pd.DataFrame(
        {
            f"column_{index:02d}_" + "x" * 20: pd.Series(
                ["value", "value", "value"], dtype="string"
            )
            for index in range(30)
        }
    )
    service, provider = _service(_planned(), ai_max_context_bytes=1024)

    service.plan(frame, "How many rows?")

    assert '"columns_truncated":true' in provider.calls[0]["user"]


def test_provider_result_without_model_metadata_is_accepted() -> None:
    service, _ = _service(_planned())

    envelope = service.plan(_frame(), "How many rows?")

    assert isinstance(envelope, PlannedEnvelope)


def test_repeated_calls_produce_identical_provider_messages() -> None:
    service, provider = _service(_planned())

    service.plan(_frame(), "How many rows?")
    service.plan(_frame(), "How many rows?")

    assert provider.calls[0] == provider.calls[1]


# ---------------------------------------------------------------------------
# Model response failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "content",
    [
        "not-json",
        "{}",
        '{"status": "planned"}',
        '{"status": "planned", "plan": {"operation": "count_rows"}, "extra": 1}',
        '{"status": "other"}',
        '{"status": "unsupported"}',
        '{"status": "unsupported", "reason_code": "not-a-code"}',
        '{"status": "planned", "plan": {"operation": "drop_everything"}}',
    ],
)
def test_malformed_responses_become_sanitized_response_errors(
    content: str,
) -> None:
    service, _ = _service(content)

    with pytest.raises(AIResponseError) as excinfo:
        service.plan(_frame(), "How many rows?")

    assert content not in str(excinfo.value)


@pytest.mark.parametrize(
    "plan",
    [
        {"operation": "sum", "column": "missing"},
        {"operation": "sum", "column": "region"},
        {"operation": "group_by", "group_by": ["missing"], "aggregations": [
            {"function": "count"}
        ]},
    ],
)
def test_dataset_invalid_plans_raise_unusable_plan(plan: dict[str, object]) -> None:
    service, _ = _service(_planned(plan))

    with pytest.raises(AIUnusablePlanError) as excinfo:
        service.plan(_frame(), "Calculate something")

    assert "missing" not in str(excinfo.value)


def test_context_preparation_failure_is_a_planning_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        planning_module,
        "build_dataset_context",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(ValueError("bad profile")),
    )
    service, provider = _service(_planned())

    with pytest.raises(AIPlanningError):
        service.plan(_frame(), "How many rows?")

    assert provider.calls == []


# ---------------------------------------------------------------------------
# Request validation and availability
# ---------------------------------------------------------------------------


def test_disabled_ai_is_rejected_before_any_work() -> None:
    provider = FakeProvider(_planned())
    service = PlanningService(
        Settings(_env_file=None, ai_enabled=False), provider
    )

    with pytest.raises(AIDisabledError):
        service.plan(_frame(), "How many rows?")

    assert provider.calls == []


@pytest.mark.parametrize("question", ["", "   ", "\n\t", None, 123, b"question"])
def test_invalid_questions_are_rejected(question: object) -> None:
    service, provider = _service(_planned())

    with pytest.raises(AIRequestError):
        service.plan(_frame(), question)  # type: ignore[arg-type]

    assert provider.calls == []


def test_overlong_questions_are_rejected() -> None:
    service, provider = _service(_planned(), ai_max_question_chars=5)

    with pytest.raises(AIRequestError):
        service.plan(_frame(), "123456")

    assert provider.calls == []


def test_capacity_exhaustion_is_immediate() -> None:
    service, provider = _service(_planned(), ai_max_concurrent_requests=1)
    assert service._slots.acquire(blocking=False)
    try:
        with pytest.raises(AICapacityError):
            service.plan(_frame(), "How many rows?")
    finally:
        service._slots.release()

    assert provider.calls == []


@pytest.mark.parametrize(
    "error",
    [AIProviderError("provider down"), AITimeoutError("provider slow")],
)
def test_provider_errors_propagate_unchanged(error: Exception) -> None:
    provider = RaisingProvider(error)
    service = PlanningService(_settings(), provider)

    with pytest.raises(type(error)) as excinfo:
        service.plan(_frame(), "How many rows?")

    assert excinfo.value is error
    assert provider.calls == 1


# ---------------------------------------------------------------------------
# Lifecycle and integration boundaries
# ---------------------------------------------------------------------------


def test_semaphore_is_released_after_success() -> None:
    service, _ = _service(_planned())

    service.plan(_frame(), "How many rows?")

    assert service._slots.acquire(blocking=False)
    service._slots.release()


def test_semaphore_is_released_after_failure() -> None:
    service, _ = _service("not-json")

    with pytest.raises(AIResponseError):
        service.plan(_frame(), "How many rows?")

    assert service._slots.acquire(blocking=False)
    service._slots.release()


def test_concurrent_requests_cannot_exceed_the_limit() -> None:
    provider = BlockingProvider(_planned())
    service = PlanningService(_settings(ai_max_concurrent_requests=1), provider)
    results: list[object] = []

    def run() -> None:
        results.append(service.plan(_frame(), "How many rows?"))

    worker = threading.Thread(target=run)
    worker.start()
    try:
        assert provider.entered.wait(5)
        with pytest.raises(AICapacityError):
            service.plan(_frame(), "How many rows?")
    finally:
        provider.release.set()
        worker.join(5)

    assert not worker.is_alive()
    assert len(results) == 1
    assert provider.calls == 1


def test_context_and_validation_share_one_column_tuple(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    described: list[object] = []
    validated: list[object] = []
    real_describe = planning_module.describe_columns
    real_validate = planning_module.validate_plan

    def spy_describe(frame: pd.DataFrame) -> object:
        columns = real_describe(frame)
        described.append(columns)
        return columns

    def spy_validate(plan: object, columns: object) -> None:
        validated.append(columns)
        real_validate(plan, columns)  # type: ignore[arg-type]

    monkeypatch.setattr(planning_module, "describe_columns", spy_describe)
    monkeypatch.setattr(planning_module, "validate_plan", spy_validate)
    service, _ = _service(_planned())

    service.plan(_frame(), "How many rows?")

    assert len(described) == 1
    assert validated[0] is described[0]


def test_plan_is_never_executed(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the analysis engine must not run during planning")

    monkeypatch.setattr(
        "datapilot.analysis.engine.AnalysisEngine.execute", explode
    )
    service, _ = _service(_planned())

    envelope = service.plan(_frame(), "How many rows?")

    assert isinstance(envelope, PlannedEnvelope)


def test_valid_statistical_plan_is_validated() -> None:
    service, _ = _service(
        _planned({"operation": "stddev", "column": "amount"})
    )

    envelope = service.plan(_frame(), "What is the sample standard deviation?")

    assert isinstance(envelope, PlannedEnvelope)
    assert not isinstance(envelope.plan, AnalysisPipeline)
    assert envelope.plan.operation == "stddev"


def test_valid_pipeline_plan_is_validated_step_by_step() -> None:
    service, _ = _service(
        _planned(
            {
                "version": 1,
                "steps": [
                    {
                        "id": "grouped",
                        "input": "dataset",
                        "plan": {
                            "operation": "group_by",
                            "group_by": ["region"],
                            "aggregations": [
                                {"function": "sum", "column": "amount"}
                            ],
                        },
                    },
                    {
                        "id": "average",
                        "input": "grouped",
                        "plan": {
                            "operation": "average",
                            "column": "sum_amount",
                        },
                    },
                ],
            }
        )
    )

    envelope = service.plan(_frame(), "Average regional total?")

    assert isinstance(envelope, PlannedEnvelope)
    assert isinstance(envelope.plan, AnalysisPipeline)
    assert [step.id for step in envelope.plan.steps] == ["grouped", "average"]


def test_invalid_pipeline_plan_is_rejected_before_execution() -> None:
    service, _ = _service(
        _planned(
            {
                "steps": [
                    {
                        "id": "first",
                        "input": "dataset",
                        "plan": {"operation": "sum", "column": "missing"},
                    }
                ]
            }
        )
    )

    with pytest.raises(AIUnusablePlanError):
        service.plan(_frame(), "Sum a missing column")
