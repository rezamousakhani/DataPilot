"""Contextual AI Analyst: follow-up API behavior, isolation, privacy, and limits."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import datapilot.api.app as app_module
from datapilot.ai.conversation import (
    WITHHELD_SUMMARY,
    ConversationStore,
)
from datapilot.ai.provider import ProviderResult
from datapilot.api.app import create_app
from datapilot.core.errors import AIProviderError
from datapilot.core.settings import Settings

CSV = (
    b"region,amount\n"
    b"north,10.5\n"
    b"south,5.0\n"
    b"north,7.0\n"
    b"east,3.0\n"
    b"south,9.0\n"
    b"north,1.0\n"
)
COUNT_PLAN = json.dumps({"status": "planned", "plan": {"operation": "count_rows"}})
COUNT_CLAIM = json.dumps({"claims": [{"kind": "count", "field": "source_row_count"}]})
SUM_PLAN = json.dumps(
    {"status": "planned", "plan": {"operation": "sum", "column": "amount"}}
)
GROUPED_PLAN = json.dumps(
    {
        "status": "planned",
        "plan": {
            "operation": "top_n",
            "group_by": ["region"],
            "aggregations": [{"function": "sum", "column": "amount"}],
            "limit": 2,
        },
    }
)
SHARING_CSV = (
    b"region,amount\n"
    b"ALPHA_GROUP_SENTINEL_71,101.5\n"
    b"BETA_GROUP_SENTINEL_82,202.5\n"
    b"ALPHA_GROUP_SENTINEL_71,7.0\n"
    b"BETA_GROUP_SENTINEL_82,8.0\n"
    b"GAMMA_GROUP_SENTINEL_93,3.0\n"
)
GAMMA_GROUPED_PLAN = json.dumps(
    {
        "status": "planned",
        "plan": {
            "operation": "top_n",
            "group_by": ["region"],
            "aggregations": [{"function": "sum", "column": "amount"}],
            "filters": [
                {
                    "column": "region",
                    "operator": "eq",
                    "value": "GAMMA_GROUP_SENTINEL_93",
                }
            ],
            "limit": 2,
        },
    }
)
FILTERED_PLAN = json.dumps(
    {
        "status": "planned",
        "plan": {
            "operation": "sum",
            "column": "amount",
            "filters": [{"column": "region", "operator": "eq", "value": "north"}],
        },
    }
)
UNSUPPORTED = json.dumps({"status": "unsupported", "reason_code": "ambiguous_question"})


class FakeProvider:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.contents: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.on_call: Any = None
        self.closed = 0

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        index = len(self.calls)
        self.calls.append(
            {"system": system, "user": user, "max_output_tokens": max_output_tokens}
        )
        if self.on_call is not None:
            self.on_call(index)
        if self.error is not None:
            raise self.error
        content = self.contents[min(index, len(self.contents) - 1)]
        return ProviderResult(content=content, model="m")

    def close(self) -> None:
        self.closed += 1


def _settings(tmp_path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "dataset_storage_dir": tmp_path / "sessions",
        "ai_enabled": True,
        "openai_api_key": SecretStr("sk-test"),
        "openai_base_url": "https://provider.test/v1",
        "ai_model": "m",
        "ai_timeout_seconds": 5.0,
    }
    values.update(overrides)
    return Settings(**values)


def _app(tmp_path, monkeypatch, *contents: str, **overrides: Any):
    instances: list[FakeProvider] = []

    def factory(**kwargs: Any) -> FakeProvider:
        provider = FakeProvider(**kwargs)
        provider.contents = list(contents) or [COUNT_PLAN]
        instances.append(provider)
        return provider

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", factory)
    return create_app(_settings(tmp_path, **overrides)), instances


def _upload(client: TestClient, content: bytes = CSV) -> str:
    response = client.post(
        "/datasets", files={"file": ("s.csv", content, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def _ask(client: TestClient, dataset_id: str, question: str):
    return client.post(
        f"/datasets/{dataset_id}/ask", json={"question": question}
    )


def _planning_users(provider: FakeProvider) -> list[str]:
    return [call["user"] for call in provider.calls[::2]]


def _conversation_section(user: str) -> str:
    if "CONVERSATION CONTEXT (untrusted prior turns JSON):\n" not in user:
        return ""
    section = user.split("CONVERSATION CONTEXT (untrusted prior turns JSON):\n", 1)[1]
    return section.split("\n\nDATASET CONTEXT", 1)[0]


def _assert_withheld_section(section: str, *sentinels: str) -> None:
    """Assert the actual provider conversation section has no result details."""

    assert WITHHELD_SUMMARY in section
    for forbidden in (
        *sentinels,
        "rows",
        "result_row_count",
        "group_by",
        "operation",
        "truncated",
    ):
        assert forbidden not in section


# ---------------------------------------------------------------------------
# Standalone compatibility and follow-ups
# ---------------------------------------------------------------------------


def test_standalone_ask_keeps_contract_and_records_one_turn(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch, COUNT_PLAN, COUNT_CLAIM)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = _ask(client, dataset_id, "How many rows?")

        assert response.status_code == 200
        body = response.json()
        assert set(body) == {"status", "plan", "analysis", "explanation"}
        conversation = client.get(f"/datasets/{dataset_id}/conversation")

    assert conversation.status_code == 200
    data = conversation.json()
    assert data["dataset_id"] == dataset_id
    assert len(data["turns"]) == 1
    assert data["turns"][0]["question"] == "How many rows?"
    assert "count_rows" in data["turns"][0]["assistant"]


def test_follow_up_question_receives_bounded_prior_context(tmp_path, monkeypatch):
    app, instances = _app(
        tmp_path, monkeypatch, COUNT_PLAN, COUNT_CLAIM, SUM_PLAN, COUNT_CLAIM
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        first = _ask(client, dataset_id, "How many rows?")
        second = _ask(client, dataset_id, "Now total the amount")
        conversation = client.get(f"/datasets/{dataset_id}/conversation").json()

    assert first.status_code == 200
    assert second.status_code == 200
    assert second.json()["analysis"]["operation"] == "sum"
    assert second.json()["analysis"]["rows"] == [{"sum_amount": 35.5}]

    provider = instances[0]
    users = _planning_users(provider)
    assert len(users) == 2
    assert "CONVERSATION CONTEXT" not in users[0]
    section = _conversation_section(users[1])
    assert "How many rows?" in section
    assert "count_rows" in section
    assert [turn["question"] for turn in conversation["turns"]] == [
        "How many rows?",
        "Now total the amount",
    ]


def test_dataset_isolation_keeps_context_per_exact_dataset(tmp_path, monkeypatch):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
    )
    with TestClient(app) as client:
        first = _upload(client)
        second = _upload(client)
        _ask(client, first, "question for first")
        _ask(client, second, "question for second")
        first_view = client.get(f"/datasets/{first}/conversation").json()
        second_view = client.get(f"/datasets/{second}/conversation").json()

    second_planning = _planning_users(instances[0])[1]
    assert "question for first" not in second_planning
    assert [t["question"] for t in first_view["turns"]] == ["question for first"]
    assert [t["question"] for t in second_view["turns"]] == ["question for second"]


def test_separate_app_sessions_never_share_conversation_context(tmp_path, monkeypatch):
    app_one, instances_one = _app(
        tmp_path / "one", monkeypatch, COUNT_PLAN, COUNT_CLAIM
    )
    with TestClient(app_one) as client:
        dataset_one = _upload(client)
        _ask(client, dataset_one, "session one question")

    app_two, instances_two = _app(
        tmp_path / "two", monkeypatch, COUNT_PLAN, COUNT_CLAIM
    )
    with TestClient(app_two) as client:
        dataset_two = _upload(client)
        _ask(client, dataset_two, "session two question")

    assert "session one question" not in _planning_users(instances_two[0])[0]
    assert app_one.state.conversation_store is not app_two.state.conversation_store


def test_derived_dataset_starts_fresh_and_parent_context_is_preserved(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
    )
    with TestClient(app) as client:
        source = _upload(client)
        _ask(client, source, "source question")
        applied = client.post(
            f"/datasets/{source}/preparations/apply",
            json={
                "operation_id": "op-context-01",
                "plan": {
                    "operations": [
                        {"kind": "filter_rows", "column": "region", "operator": "eq", "value": "north"}
                    ]
                },
            },
        )
        assert applied.status_code == 201
        derived = applied.json()["dataset_id"]
        _ask(client, derived, "derived question")
        derived_view = client.get(f"/datasets/{derived}/conversation").json()
        source_view = client.get(f"/datasets/{source}/conversation").json()

    assert "source question" not in _planning_users(instances[0])[1]
    assert [t["question"] for t in derived_view["turns"]] == ["derived question"]
    assert [t["question"] for t in source_view["turns"]] == ["source question"]


# ---------------------------------------------------------------------------
# Bounds and expiry
# ---------------------------------------------------------------------------


def test_ttl_expiry_resets_context_before_next_provider_call(tmp_path, monkeypatch):
    now = [100.0]
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_context_ttl_seconds=5,
    )
    with TestClient(app) as client:
        app.state.conversation_store = ConversationStore(
            app.state.settings, clock=lambda: now[0]
        )
        dataset_id = _upload(client)
        _ask(client, dataset_id, "first question")
        now[0] = 106.0
        assert client.get(f"/datasets/{dataset_id}/conversation").json()["turns"] == []
        _ask(client, dataset_id, "second question")

    assert "first question" not in _planning_users(instances[0])[1]


def test_max_turns_prunes_oldest_turn_from_prompt(tmp_path, monkeypatch):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_context_max_turns=1,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        _ask(client, dataset_id, "question one")
        _ask(client, dataset_id, "question two")
        _ask(client, dataset_id, "question three")

    users = _planning_users(instances[0])
    assert "question one" in _conversation_section(users[1])
    third = _conversation_section(users[2])
    assert "question one" not in third
    assert "question two" in third


def test_conversation_section_respects_configured_byte_limit(tmp_path, monkeypatch):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_context_max_bytes=180,
        ai_context_max_message_chars=48,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        _ask(client, dataset_id, "first " + "q" * 40)
        _ask(client, dataset_id, "second " + "q" * 40)

    section = _conversation_section(_planning_users(instances[0])[1])
    assert section
    assert len(section.encode("utf-8")) <= 180


def test_oversized_question_is_rejected_without_context_or_provider_call(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path, monkeypatch, COUNT_PLAN, COUNT_CLAIM, ai_max_question_chars=10
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = _ask(client, dataset_id, "x" * 11)
        conversation = client.get(f"/datasets/{dataset_id}/conversation").json()

    assert response.status_code in {400, 422}
    assert instances[0].calls == []
    assert conversation["turns"] == []


# ---------------------------------------------------------------------------
# Privacy and aggregate sharing
# ---------------------------------------------------------------------------


def test_aggregate_sharing_disabled_withholds_previous_results_from_prompt(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        GROUPED_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_share_aggregate_results=False,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        first = _ask(client, dataset_id, "Which region has the most sales?")
        _ask(client, dataset_id, "Now count the rows")
        view = client.get(f"/datasets/{dataset_id}/conversation").json()

    assert first.status_code == 200
    # The caller still receives the deterministic rows; the model does not.
    assert any("north" in json.dumps(row) for row in first.json()["analysis"]["rows"])
    section = _conversation_section(_planning_users(instances[0])[1])
    assert "north" not in section
    assert "rows" not in section
    assert "result_row_count" not in section
    assert view["turns"][0]["assistant"] == WITHHELD_SUMMARY


def test_aggregate_sharing_enabled_sends_only_bounded_verified_context(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        GROUPED_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_share_aggregate_results=True,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        _ask(client, dataset_id, "Which region has the most sales?")
        _ask(client, dataset_id, "Now count the rows")

    section = _conversation_section(_planning_users(instances[0])[1])
    assert "north" in section
    assert "operation" in section
    assert "SELECT" not in section
    assert "parameter_count" not in section
    assert "sql" not in section.lower()
    assert len(section.encode("utf-8")) <= app.state.settings.ai_context_max_bytes


def test_filter_values_and_raw_dataset_cells_never_enter_prompt(tmp_path, monkeypatch):
    secret_cell = "PRIVATE_CELL_SENTINEL_91"
    csv = f"region,amount\n{secret_cell},10\nnorth,20\n".encode()
    app, instances = _app(
        tmp_path, monkeypatch, FILTERED_PLAN, COUNT_CLAIM, COUNT_PLAN, COUNT_CLAIM
    )
    with TestClient(app) as client:
        dataset_id = client.post(
            "/datasets", files={"file": ("s.csv", csv, "text/csv")}
        ).json()["dataset_id"]
        _ask(client, dataset_id, "What is the filtered total?")
        _ask(client, dataset_id, "Now count the rows")

    planning = _planning_users(instances[0])[1]
    section = _conversation_section(planning)
    assert secret_cell not in planning
    # The plan's bound filter value ("north") is never copied into context.
    assert "north" not in section
    assert "value" not in section


def test_enabled_to_disabled_withholds_previous_aggregates_from_prompt(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        GROUPED_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_share_aggregate_results=True,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client, SHARING_CSV)
        first = _ask(client, dataset_id, "Which group has the highest total?")
        enabled_view = client.get(f"/datasets/{dataset_id}/conversation").json()
        stored_summary = app.state.conversation_store.turns(dataset_id)[0].assistant
        assert first.status_code == 200
        assert "ALPHA_GROUP_SENTINEL_71" in stored_summary
        assert "108.5" in stored_summary
        assert enabled_view["turns"][0]["assistant"] == stored_summary

        app.state.settings.ai_share_aggregate_results = False
        second = _ask(client, dataset_id, "Now count the rows")
        disabled_view = client.get(f"/datasets/{dataset_id}/conversation").json()
        raw_after_disable = app.state.conversation_store.turns(dataset_id)[0].assistant

    assert second.status_code == 200
    section = _conversation_section(_planning_users(instances[0])[1])
    _assert_withheld_section(
        section,
        "ALPHA_GROUP_SENTINEL_71",
        "BETA_GROUP_SENTINEL_82",
        "108.5",
        "210.5",
    )
    assert "Which group has the highest total?" in section
    assert raw_after_disable == stored_summary
    assert disabled_view["turns"][0]["assistant"] == WITHHELD_SUMMARY


def test_disabled_to_enabled_never_reconstructs_a_withheld_summary(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        GROUPED_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_share_aggregate_results=False,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client, SHARING_CSV)
        first = _ask(client, dataset_id, "Which group has the highest total?")
        view = client.get(f"/datasets/{dataset_id}/conversation").json()
        stored_summary = app.state.conversation_store.turns(dataset_id)[0].assistant
        assert first.status_code == 200
        assert stored_summary == WITHHELD_SUMMARY
        assert view["turns"][0]["assistant"] == WITHHELD_SUMMARY

        app.state.settings.ai_share_aggregate_results = True
        second = _ask(client, dataset_id, "Now count the rows")

    assert second.status_code == 200
    section = _conversation_section(_planning_users(instances[0])[1])
    assert "Which group has the highest total?" in section
    _assert_withheld_section(
        section,
        "ALPHA_GROUP_SENTINEL_71",
        "BETA_GROUP_SENTINEL_82",
        "GAMMA_GROUP_SENTINEL_93",
        "108.5",
        "210.5",
        "3.0",
    )


def test_multiple_enabled_turns_are_all_withheld_after_disabling(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        GROUPED_PLAN,
        COUNT_CLAIM,
        GAMMA_GROUPED_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_share_aggregate_results=True,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client, SHARING_CSV)
        first = _ask(client, dataset_id, "Which groups have the highest totals?")
        second = _ask(client, dataset_id, "Show the smallest group total")
        raw_before_disable = [
            turn.assistant
            for turn in app.state.conversation_store.turns(dataset_id)
        ]
        assert first.status_code == 200
        assert second.status_code == 200
        assert "ALPHA_GROUP_SENTINEL_71" in raw_before_disable[0]
        assert "GAMMA_GROUP_SENTINEL_93" in raw_before_disable[1]

        app.state.settings.ai_share_aggregate_results = False
        third = _ask(client, dataset_id, "Now count the rows")
        raw_after_disable = [
            turn.assistant
            for turn in app.state.conversation_store.turns(dataset_id)
        ]

    assert third.status_code == 200
    section = _conversation_section(_planning_users(instances[0])[2])
    assert "Which groups have the highest totals?" in section
    assert "Show the smallest group total" in section
    _assert_withheld_section(
        section,
        "ALPHA_GROUP_SENTINEL_71",
        "BETA_GROUP_SENTINEL_82",
        "GAMMA_GROUP_SENTINEL_93",
        "108.5",
        "210.5",
        "3.0",
    )
    assert section.count(WITHHELD_SUMMARY) == 2
    assert raw_after_disable[:2] == raw_before_disable


def test_reenabling_sharing_restores_only_previously_permitted_summary(
    tmp_path, monkeypatch
):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        GROUPED_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
        ai_share_aggregate_results=True,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client, SHARING_CSV)
        first = _ask(client, dataset_id, "Which group has the highest total?")
        assert first.status_code == 200

        app.state.settings.ai_share_aggregate_results = False
        second = _ask(client, dataset_id, "Now count the rows")
        assert second.status_code == 200

        app.state.settings.ai_share_aggregate_results = True
        third = _ask(client, dataset_id, "How many rows remain?")

    assert third.status_code == 200
    users = _planning_users(instances[0])
    disabled_section = _conversation_section(users[1])
    _assert_withheld_section(
        disabled_section,
        "ALPHA_GROUP_SENTINEL_71",
        "BETA_GROUP_SENTINEL_82",
        "108.5",
        "210.5",
    )
    assert "Which group has the highest total?" in disabled_section

    reenabled_section = _conversation_section(users[2])
    assert "Which group has the highest total?" in reenabled_section
    assert "Now count the rows" in reenabled_section
    assert "ALPHA_GROUP_SENTINEL_71" in reenabled_section
    assert "108.5" in reenabled_section
    assert reenabled_section.count(WITHHELD_SUMMARY) == 1


# ---------------------------------------------------------------------------
# Stale plans, failures, clearing, and races
# ---------------------------------------------------------------------------


def test_stale_plan_from_context_is_revalidated_and_rejected(tmp_path, monkeypatch):
    invalid_plan = json.dumps(
        {"status": "planned", "plan": {"operation": "sum", "column": "amount"}}
    )
    app, _ = _app(
        tmp_path, monkeypatch, COUNT_PLAN, COUNT_CLAIM, invalid_plan, COUNT_CLAIM
    )
    with TestClient(app) as client:
        source = _upload(client)
        _ask(client, source, "source question")
        applied = client.post(
            f"/datasets/{source}/preparations/apply",
            json={
                "operation_id": "op-context-02",
                "plan": {
                    "operations": [
                        {"kind": "drop_columns", "columns": ["amount"]}
                    ]
                },
            },
        )
        derived = applied.json()["dataset_id"]
        response = _ask(client, derived, "follow up on the old metric")
        conversation = client.get(f"/datasets/{derived}/conversation").json()

    assert response.status_code == 422
    assert response.json()["error"] == "ai_plan_unusable"
    assert conversation["turns"] == []


def test_unsupported_and_failed_requests_do_not_add_context(tmp_path, monkeypatch):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        UNSUPPORTED,
        COUNT_PLAN,
        COUNT_CLAIM,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        assert _ask(client, dataset_id, "first question").status_code == 200
        refused = _ask(client, dataset_id, "ambiguous question")
        assert refused.status_code == 200
        assert refused.json()["status"] == "unsupported"

        provider = instances[0]
        provider.error = AIProviderError("provider down")
        failed = _ask(client, dataset_id, "failed question")
        assert failed.status_code == 502
        conversation = client.get(f"/datasets/{dataset_id}/conversation").json()

    assert [turn["question"] for turn in conversation["turns"]] == [
        "first question"
    ]


def test_clear_endpoint_clears_context_without_touching_dataset(tmp_path, monkeypatch):
    app, instances = _app(
        tmp_path,
        monkeypatch,
        COUNT_PLAN,
        COUNT_CLAIM,
        COUNT_PLAN,
        COUNT_CLAIM,
    )
    with TestClient(app) as client:
        dataset_id = _upload(client)
        _ask(client, dataset_id, "first question")
        cleared = client.delete(f"/datasets/{dataset_id}/conversation")
        assert cleared.status_code == 204
        view = client.get(f"/datasets/{dataset_id}/conversation").json()
        metadata = client.get(f"/datasets/{dataset_id}")
        _ask(client, dataset_id, "second question")

    assert view["turns"] == []
    assert metadata.status_code == 200
    assert "first question" not in _planning_users(instances[0])[1]


def test_clear_during_in_flight_request_prevents_context_resurrection(
    tmp_path, monkeypatch
):
    app, instances = _app(tmp_path, monkeypatch, COUNT_PLAN, COUNT_CLAIM)

    def clear_on_planning(index: int) -> None:
        if index == 0:
            app.state.conversation_store.discard(dataset_id_holder[0])

    dataset_id_holder: list[str] = [""]
    with TestClient(app) as client:
        dataset_id = _upload(client)
        dataset_id_holder[0] = dataset_id
        instances[0].on_call = clear_on_planning
        response = _ask(client, dataset_id, "question")
        conversation = client.get(f"/datasets/{dataset_id}/conversation").json()

    assert response.status_code == 200
    assert conversation["turns"] == []
