"""Automatic insights API: deterministic results, lifecycle, and AI narrative."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import datapilot.api.app as app_module
from datapilot.ai.insight_narrative import (
    build_insight_narrative_payload,
    deterministic_fallback_narrative,
)
from datapilot.ai.provider import ProviderResult
from datapilot.api.app import create_app
from datapilot.core.errors import AIProviderError
from datapilot.core.settings import Settings
from datapilot.insights import build_dataset_insights
from datapilot.schemas.insights import DatasetInsightsResponse

CSV = (
    b"region,amount,note\n"
    b"north,10,alpha\n"
    b"south,20,beta\n"
    b"north,30,gamma\n"
    b"south,40,delta\n"
    b"east,1000,epsilon\n"
    b"east,5,zeta\n"
)


class FakeProvider:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.contents: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.error: Exception | None = None
        self.closed = 0

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        index = len(self.calls)
        self.calls.append(
            {"system": system, "user": user, "max_output_tokens": max_output_tokens}
        )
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
        provider.contents = list(contents)
        instances.append(provider)
        return provider

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", factory)
    return create_app(_settings(tmp_path, **overrides)), instances


def _upload(client: TestClient, content: bytes = CSV) -> str:
    response = client.post(
        "/datasets", files={"file": ("insights.csv", content, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def _narrative_json(
    insight_id: str,
    *,
    headline: str = "Key findings",
    overview: str = "The data has useful findings.",
    explanation: str = "This finding matters for review.",
    action: str = "Review the evidence.",
    questions: list[str] | None = None,
) -> str:
    return json.dumps(
        {
            "headline": headline,
            "overview": overview,
            "insights": [
                {
                    "insight_id": insight_id,
                    "explanation": explanation,
                    "suggested_action": action,
                }
            ],
            "follow_up_questions": questions or ["What drives this finding?"],
        }
    )


# ---------------------------------------------------------------------------
# Deterministic endpoint and lifecycle
# ---------------------------------------------------------------------------


def test_get_insights_returns_bounded_deterministic_findings(tmp_path, monkeypatch):
    app, instances = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = client.get(f"/datasets/{dataset_id}/insights")
        metadata_before = client.get(f"/datasets/{dataset_id}").json()
        preview_before = client.get(
            f"/datasets/{dataset_id}/preview?limit=10"
        ).json()

    assert response.status_code == 200
    body = response.json()
    assert body["dataset_id"] == dataset_id
    assert body["row_count"] == 6
    assert body["column_count"] == 3
    assert body["limits"]["max_insights"] == app.state.settings.insights_max_insights
    assert body["insights"]
    for insight in body["insights"]:
        assert set(insight) == {
            "id",
            "category",
            "kind",
            "title",
            "description",
            "severity",
            "confidence",
            "confidence_note",
            "columns",
            "evidence",
            "sample_size",
            "scope",
            "detection_method",
            "suggested_action",
        }
        assert insight["evidence"]
        assert insight["sample_size"] >= 0
    # Reading insights is read-only.
    assert client.get(f"/datasets/{dataset_id}").json() == metadata_before
    assert (
        client.get(f"/datasets/{dataset_id}/preview?limit=10").json()
        == preview_before
    )
    assert instances[0].calls == []


def test_insights_are_isolated_per_dataset_and_derived_version(tmp_path, monkeypatch):
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        first = _upload(client)
        second = _upload(client, b"x\n1\n2\n3\n4\n5\n6\n7\n8\n9\n10\n")
        first_body = client.get(f"/datasets/{first}/insights").json()
        second_body = client.get(f"/datasets/{second}/insights").json()

        applied = client.post(
            f"/datasets/{first}/preparations/apply",
            json={
                "operation_id": "op-insights-01",
                "plan": {
                    "operations": [
                        {"kind": "drop_columns", "columns": ["note"]}
                    ]
                },
            },
        )
        assert applied.status_code == 201
        derived = applied.json()["dataset_id"]
        derived_body = client.get(f"/datasets/{derived}/insights").json()

    assert first_body["dataset_id"] == first
    assert second_body["dataset_id"] == second
    assert all("note" not in insight["columns"] for insight in second_body["insights"])
    assert derived_body["dataset_id"] == derived
    assert derived_body["column_count"] == 2
    assert all("note" not in insight["columns"] for insight in derived_body["insights"])


def test_insights_endpoints_return_safe_errors_for_missing_datasets(
    tmp_path, monkeypatch
):
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        missing = "0" * 32
        assert client.get(f"/datasets/{missing}/insights").status_code == 404
        assert (
            client.post(f"/datasets/{missing}/insights/narrative").status_code == 404
        )
        assert client.get("/datasets/not-an-id/insights").status_code == 400


def test_narrative_requires_ai_when_disabled(tmp_path, monkeypatch):
    app, instances = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        assert client.get(f"/datasets/{dataset_id}/insights").status_code == 200

    disabled = create_app(
        Settings(
            _env_file=None,
            dataset_storage_dir=tmp_path / "sessions2",
            ai_enabled=False,
        )
    )
    with TestClient(disabled) as client:
        dataset_id = _upload(client)
        response = client.post(f"/datasets/{dataset_id}/insights/narrative")
    assert response.status_code == 503
    assert response.json()["error"] == "ai_disabled"


# ---------------------------------------------------------------------------
# AI narrative success, validation, and fallback
# ---------------------------------------------------------------------------


def test_ai_narrative_uses_verified_insights_and_rejects_unverified_claims(
    tmp_path, monkeypatch
):
    app, instances = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        insights_body = client.get(f"/datasets/{dataset_id}/insights").json()
        insight = insights_body["insights"][0]
        instances[0].contents = [_narrative_json(insight["id"])]
        response = client.post(f"/datasets/{dataset_id}/insights/narrative")

    assert response.status_code == 200
    body = response.json()
    assert body["dataset_id"] == dataset_id
    narrative = body["narrative"]
    assert narrative["source"] == "ai_assisted"
    assert narrative["verified"] is True
    assert narrative["insights"][0]["insight_id"] == insight["id"]
    assert narrative["follow_up_questions"] == ["What drives this finding?"]

    call = instances[0].calls[0]
    assert "insight narrative component" in call["system"].lower()
    assert "VERIFIED INSIGHTS (untrusted JSON):" in call["user"]
    assert insight["id"] in call["user"]
    assert "SELECT" not in call["user"]
    assert "dataset_id" not in call["user"]


@pytest.mark.parametrize(
    "make_content",
    [
        lambda insight_id: "not json",
        lambda insight_id: json.dumps({"headline": "x"}),
        lambda insight_id: _narrative_json("ins-missing000000"),
        lambda insight_id: _narrative_json(
            insight_id, explanation="This causes profit to increase."
        ),
        lambda insight_id: _narrative_json(
            insight_id, explanation="The value is 987654."
        ),
        lambda insight_id: _narrative_json(
            insight_id, explanation="This is statistically significant."
        ),
    ],
    ids=[
        "malformed",
        "missing_fields",
        "unknown_id",
        "causal_claim",
        "invented_number",
        "significance_claim",
    ],
)
def test_ai_narrative_falls_back_when_draft_is_unsafe(
    tmp_path, monkeypatch, make_content
):
    app, instances = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        insights_body = client.get(f"/datasets/{dataset_id}/insights").json()
        insight = insights_body["insights"][0]
        instances[0].contents = [make_content(insight["id"])]
        response = client.post(f"/datasets/{dataset_id}/insights/narrative")

    assert response.status_code == 200
    narrative = response.json()["narrative"]
    assert narrative["source"] == "deterministic_fallback"
    assert narrative["verified"] is True
    assert narrative["insights"]
    assert {item["insight_id"] for item in narrative["insights"]} <= {
        item["id"] for item in insights_body["insights"]
    }
    # Deterministic insights remain available alongside the fallback.
    assert insights_body["insights"]


def test_ai_narrative_provider_failure_and_no_insights_fallback(tmp_path, monkeypatch):
    app, instances = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        instances[0].error = AIProviderError("provider down")
        failed = client.post(f"/datasets/{dataset_id}/insights/narrative")
        assert failed.status_code == 200
        assert failed.json()["narrative"]["source"] == "deterministic_fallback"
        calls_after_failure = len(instances[0].calls)

        # A dataset with too little data has no insights and needs no provider call.
        tiny = _upload(client, b"a\n1\n2\n")
        instances[0].error = None
        empty = client.post(f"/datasets/{tiny}/insights/narrative")
        assert empty.status_code == 200
        assert empty.json()["narrative"]["source"] == "deterministic_fallback"
        assert empty.json()["narrative"]["insights"] == []
        assert len(instances[0].calls) == calls_after_failure


def test_narrative_payload_is_bounded_allowlisted_and_has_no_raw_values():
    frame = __import__("pandas").DataFrame(
        {
            "region": ["north", "south"] * 10,
            "amount": [10.0, 20.0] * 10,
            "note": ["SECRET_CELL_SENTINEL_91"] * 20,
        }
    )
    response = build_dataset_insights(frame, dataset_id="a" * 32)
    payload, ids = build_insight_narrative_payload(response, max_bytes=8192)

    assert ids == [item["id"] for item in payload["insights"]]
    assert "dataset_id" not in payload
    assert all(set(item) == {
        "id",
        "category",
        "kind",
        "title",
        "description",
        "severity",
        "confidence",
        "confidence_note",
        "columns",
        "evidence",
        "sample_size",
        "scope",
        "detection_method",
        "suggested_action",
    } for item in payload["insights"])
    serialized = json.dumps(payload)
    assert "SECRET_CELL_SENTINEL_91" not in serialized
    assert "SELECT" not in serialized

    with pytest.raises(ValueError):
        build_insight_narrative_payload(response, max_bytes=100)


def test_narrative_payload_prunes_insights_to_fit_byte_limit():
    from datapilot.ai.context import serialize_context

    frame = __import__("pandas").DataFrame(
        {
            "region": ["north", "south"] * 10,
            "amount": [10.0, 20.0] * 10,
        }
    )
    response = build_dataset_insights(frame, dataset_id="a" * 32)
    assert len(response.insights) > 1
    full_payload, full_ids = build_insight_narrative_payload(
        response, max_bytes=8192
    )
    full_size = len(serialize_context(full_payload).encode("utf-8"))

    payload, ids = build_insight_narrative_payload(
        response, max_bytes=full_size - 1
    )
    assert 1 <= len(ids) < len(full_ids)
    assert len(serialize_context(payload).encode("utf-8")) <= full_size - 1
