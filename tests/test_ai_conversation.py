"""Bounded conversation context: store limits, privacy, and prompt integration."""

from __future__ import annotations

import json
import threading

import pandas as pd
import pytest
from pydantic import SecretStr

from datapilot.ai.conversation import (
    MAX_CONTEXT_RESULT_ROWS,
    WITHHELD_SUMMARY,
    ConversationStore,
    ConversationTurn,
    bound_message,
    bound_turns,
    build_assistant_summary,
    conversation_bytes,
)
from datapilot.ai.planning import PlanningService
from datapilot.ai.prompts import build_planning_user_message
from datapilot.ai.provider import ProviderResult
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.plan import AnalysisPlan
from datapilot.core.settings import Settings

CONTEXT = {"dataset": {"row_count": 2, "column_count": 2}, "columns": []}
PLANNED = json.dumps({"status": "planned", "plan": {"operation": "count_rows"}})


class _FakeProvider:
    def __init__(self, content: str = PLANNED) -> None:
        self.content = content
        self.calls: list[dict[str, object]] = []

    def complete(
        self,
        *,
        system: str,
        user: str,
        max_output_tokens: int,
    ) -> ProviderResult:
        self.calls.append(
            {"system": system, "user": user, "max_output_tokens": max_output_tokens}
        )
        return ProviderResult(content=self.content, model="m")


def _settings(**overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        ai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        **overrides,
    )


def _result(rows: list[dict[str, object]] | None = None):
    frame = pd.DataFrame(
        {
            "region": ["north", "south", "north", "south"],
            "amount": [10.0, 20.0, 30.0, 40.0],
        }
    )
    plan = AnalysisPlan(
        operation="group_by",
        group_by=["region"],
        aggregations=[{"function": "sum", "column": "amount"}],
        filters=[{"column": "amount", "operator": "gt", "value": 1.5}],
    )
    return AnalysisEngine(Settings(_env_file=None)).execute("ds", frame, plan)


# ---------------------------------------------------------------------------
# Message and turn bounds
# ---------------------------------------------------------------------------


def test_bound_message_is_deterministic_and_bounded() -> None:
    assert bound_message("short", 10) == "short"
    cut = bound_message("x" * 20, 10)
    assert len(cut) == 10
    assert cut.endswith("…")
    assert bound_message("x" * 20, 10) == cut


def test_bound_turns_keeps_newest_turns_within_turn_limit() -> None:
    turns = [ConversationTurn(question=f"q{i}", assistant=f"a{i}") for i in range(5)]

    bounded = bound_turns(
        turns, max_turns=2, max_bytes=1000, max_message_chars=50
    )

    assert [turn.question for turn in bounded] == ["q3", "q4"]


def test_bound_turns_prunes_oldest_to_fit_byte_limit() -> None:
    turns = [
        ConversationTurn(question="q" * 40, assistant="a" * 40),
        ConversationTurn(question="new question", assistant="new answer"),
    ]
    limit = 80

    bounded = bound_turns(
        turns, max_turns=5, max_bytes=limit, max_message_chars=40
    )

    assert conversation_bytes(bounded) <= limit
    assert len(bounded) == 1
    assert bounded[0].question == "new question"


def test_bound_turns_truncates_individual_messages() -> None:
    turn = ConversationTurn(question="q" * 50, assistant="a" * 50)

    bounded = bound_turns(
        [turn], max_turns=5, max_bytes=1000, max_message_chars=20
    )

    assert len(bounded) == 1
    assert len(bounded[0].question) == 20
    assert len(bounded[0].assistant) == 20


@pytest.mark.parametrize("bad", [None, [], "not a sequence", [object()]])
def test_bound_turns_fails_closed_for_malformed_input(bad: object) -> None:
    assert bound_turns(
        bad,  # type: ignore[arg-type]
        max_turns=3,
        max_bytes=512,
        max_message_chars=50,
    ) == ()


# ---------------------------------------------------------------------------
# Store lifecycle
# ---------------------------------------------------------------------------


def test_ttl_expiry_removes_turns_and_invalidates_old_epoch() -> None:
    now = [100.0]
    store = ConversationStore(_settings(ai_context_ttl_seconds=10), clock=lambda: now[0])
    snapshot = store.snapshot("a" * 32)
    assert store.append_turn(
        "a" * 32, snapshot.epoch, ConversationTurn("q", "a")
    )
    assert len(store.turns("a" * 32)) == 1

    now[0] = 111.0
    assert store.turns("a" * 32) == ()
    assert store.append_turn(
        "a" * 32, snapshot.epoch, ConversationTurn("stale", "stale")
    ) is False
    fresh = store.snapshot("a" * 32)
    assert fresh.epoch != snapshot.epoch
    assert fresh.turns == ()


def test_append_prunes_to_max_turns_and_refreshes_ttl() -> None:
    now = [0.0]
    store = ConversationStore(
        _settings(ai_context_ttl_seconds=10, ai_context_max_turns=2),
        clock=lambda: now[0],
    )
    dataset_id = "a" * 32
    snapshot = store.snapshot(dataset_id)
    for index in range(3):
        now[0] += 1.0
        assert store.append_turn(
            dataset_id,
            snapshot.epoch,
            ConversationTurn(f"q{index}", f"a{index}"),
        )
    assert [turn.question for turn in store.turns(dataset_id)] == ["q1", "q2"]


def test_store_enforces_serialized_byte_limit() -> None:
    store = ConversationStore(
        _settings(
            ai_context_max_bytes=96,
            ai_context_max_message_chars=32,
            ai_context_max_turns=10,
        )
    )
    dataset_id = "a" * 32
    snapshot = store.snapshot(dataset_id)
    for index in range(4):
        store.append_turn(
            dataset_id,
            snapshot.epoch,
            ConversationTurn(f"question {index}", "x" * 32),
        )
    turns = store.turns(dataset_id)
    assert conversation_bytes(turns) <= 96
    assert turns


def test_max_conversations_evicts_oldest_dataset() -> None:
    store = ConversationStore(_settings(ai_context_max_conversations=2))
    first = store.snapshot("a" * 32)
    store.snapshot("b" * 32)
    store.snapshot("c" * 32)

    assert store.turns("a" * 32) == ()
    assert store.append_turn(
        "a" * 32, first.epoch, ConversationTurn("q", "a")
    ) is False


def test_clear_invalidates_epoch_and_does_not_remove_dataset_state_bounds() -> None:
    store = ConversationStore(_settings())
    dataset_id = "a" * 32
    snapshot = store.snapshot(dataset_id)
    store.append_turn(dataset_id, snapshot.epoch, ConversationTurn("q", "a"))

    assert store.clear(dataset_id) is True
    assert store.turns(dataset_id) == ()
    assert store.append_turn(
        dataset_id, snapshot.epoch, ConversationTurn("late", "late")
    ) is False
    assert store.clear(dataset_id) is False


def test_discard_forgets_context_for_deleted_dataset() -> None:
    store = ConversationStore(_settings())
    dataset_id = "a" * 32
    snapshot = store.snapshot(dataset_id)
    store.append_turn(dataset_id, snapshot.epoch, ConversationTurn("q", "a"))

    store.discard(dataset_id)

    assert store.turns(dataset_id) == ()
    assert store.append_turn(
        dataset_id, snapshot.epoch, ConversationTurn("q", "a")
    ) is False


def test_concurrent_appends_are_atomic_and_bounded() -> None:
    store = ConversationStore(_settings(ai_context_max_turns=20))
    dataset_id = "a" * 32
    snapshot = store.snapshot(dataset_id)
    barrier = threading.Barrier(12)
    results: list[bool] = []
    lock = threading.Lock()

    def append(index: int) -> None:
        barrier.wait()
        ok = store.append_turn(
            dataset_id,
            snapshot.epoch,
            ConversationTurn(f"q{index}", f"a{index}"),
        )
        with lock:
            results.append(ok)

    threads = [threading.Thread(target=append, args=(i,)) for i in range(12)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5.0)

    assert results == [True] * 12
    turns = store.turns(dataset_id)
    assert len(turns) == 12
    assert {turn.question for turn in turns} == {f"q{i}" for i in range(12)}


def test_clear_during_in_flight_append_discards_the_append() -> None:
    store = ConversationStore(_settings())
    dataset_id = "a" * 32
    snapshot = store.snapshot(dataset_id)
    store.clear(dataset_id)

    assert store.append_turn(
        dataset_id, snapshot.epoch, ConversationTurn("q", "a")
    ) is False
    assert store.turns(dataset_id) == ()


# ---------------------------------------------------------------------------
# Assistant summary privacy
# ---------------------------------------------------------------------------


def test_summary_withheld_when_sharing_is_disabled() -> None:
    result = _result()

    summary = build_assistant_summary(
        result, share_aggregates=False, max_chars=500
    )

    assert summary == WITHHELD_SUMMARY
    assert "north" not in summary
    assert "result_row_count" not in summary
    assert "SELECT" not in summary
    assert "40" not in summary
    assert "1.5" not in summary


def test_summary_is_bounded_and_contains_no_sql_or_filter_values_when_enabled() -> None:
    result = _result()

    summary = build_assistant_summary(result, share_aggregates=True, max_chars=500)

    assert "group_by" in summary
    assert "1.5" not in summary
    assert "SELECT" not in summary
    assert "parameter_count" not in summary
    parsed = json.loads(summary)
    assert parsed["filters"] == [{"column": "amount", "operator": "gt"}]
    assert len(parsed.get("rows", [])) <= MAX_CONTEXT_RESULT_ROWS


def test_summary_respects_small_message_limit() -> None:
    result = _result()

    summary = build_assistant_summary(result, share_aggregates=True, max_chars=40)

    assert len(summary) <= 40
    assert "SELECT" not in summary


# ---------------------------------------------------------------------------
# Prompt and planning service integration
# ---------------------------------------------------------------------------


def test_planning_message_omits_conversation_section_when_absent() -> None:
    message = build_planning_user_message(
        "How many rows?", CONTEXT, max_question_chars=100
    )

    assert "CONVERSATION CONTEXT" not in message
    assert message.startswith("UNTRUSTED INPUT.")


def test_planning_message_embeds_bounded_conversation_section() -> None:
    conversation = [
        {"question": "Which region is largest?", "assistant": '{"operation":"top_n"}'}
    ]

    message = build_planning_user_message(
        "Now only the north region",
        CONTEXT,
        max_question_chars=100,
        conversation=conversation,
    )

    assert "CONVERSATION CONTEXT (untrusted prior turns JSON):" in message
    assert "Which region is largest?" in message
    assert message.index("CONVERSATION CONTEXT") < message.index("DATASET CONTEXT")


def test_planning_service_bounds_conversation_before_provider_call() -> None:
    provider = _FakeProvider()
    service = PlanningService(
        _settings(
            ai_context_max_turns=2,
            ai_context_max_bytes=200,
            ai_context_max_message_chars=32,
        ),
        provider,
    )
    frame = pd.DataFrame({"region": ["north"], "amount": [1.0]})
    conversation = [
        ConversationTurn(question="old " + "x" * 100, assistant="a" * 100),
        ConversationTurn(question="second question", assistant="second answer"),
        ConversationTurn(question="third question", assistant="third answer"),
    ]

    service.plan(frame, "follow up", conversation=conversation)

    user = provider.calls[0]["user"]
    section = user.split("CONVERSATION CONTEXT (untrusted prior turns JSON):\n", 1)[1]
    serialized = section.split("\n\nDATASET CONTEXT", 1)[0]
    assert len(serialized.encode("utf-8")) <= 200
    assert "old " not in serialized
    assert "second question" in serialized
    assert "third question" in serialized
