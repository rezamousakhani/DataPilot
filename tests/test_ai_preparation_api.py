"""HTTP contract tests for AI preparation planning."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import datapilot.api.app as app_module
from datapilot.ai.provider import ProviderResult
from datapilot.api.app import create_app
from datapilot.core.settings import Settings

CSV = b"region,amount,status\nnorth,10,new\nsouth,20,new\n"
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
        self.calls: list[dict[str, Any]] = []

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        self.calls.append({"system": system, "user": user})
        return ProviderResult(content=self.content, model="m")

    def close(self) -> None:
        return None


def _app(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    content: str = VALID,
    *,
    ai_enabled: bool = True,
):
    instances: list[_FakeProvider] = []

    def factory(**_kwargs: Any) -> _FakeProvider:
        provider = _FakeProvider(content)
        instances.append(provider)
        return provider

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", factory)
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        ai_enabled=ai_enabled,
        openai_api_key=SecretStr("test-only"),
    )
    return create_app(settings), instances


def _upload(client: TestClient) -> str:
    response = client.post(
        "/datasets", files={"file": ("sales.csv", CSV, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def _plan(client: TestClient, dataset_id: str, **body: Any):
    payload = {"question": "Remove duplicate rows", **body}
    return client.post(
        f"/datasets/{dataset_id}/preparations/plan", json=payload
    )


def test_plan_endpoint_returns_a_validated_preparation_plan(
    tmp_path, monkeypatch
) -> None:
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        response = _plan(client, _upload(client))

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "planned"
    assert body["plan"]["operations"] == [
        {"kind": "drop_duplicates", "columns": None}
    ]


def test_plan_endpoint_accepts_a_current_plan_draft(tmp_path, monkeypatch) -> None:
    app, instances = _app(tmp_path, monkeypatch)
    current = {
        "version": 1,
        "operations": [{"kind": "drop_duplicates", "columns": ["region"]}],
    }
    with TestClient(app) as client:
        response = _plan(client, _upload(client), current_plan=current)

    assert response.status_code == 200
    assert "CURRENT PLAN DRAFT" in instances[0].calls[0]["user"]
    assert "region" in instances[0].calls[0]["user"]


def test_plan_endpoint_returns_bounded_unsupported_envelope(
    tmp_path, monkeypatch
) -> None:
    unsupported = json.dumps(
        {"status": "unsupported", "reason_code": "ambiguous_question"}
    )
    app, _ = _app(tmp_path, monkeypatch, unsupported)
    with TestClient(app) as client:
        response = _plan(client, _upload(client), question="Make it cleaner")

    assert response.status_code == 200
    assert response.json() == {
        "status": "unsupported",
        "reason_code": "ambiguous_question",
    }


def test_plan_endpoint_rejects_a_plan_invalid_for_the_dataset(
    tmp_path, monkeypatch
) -> None:
    invalid = json.dumps(
        {
            "status": "planned",
            "plan": {
                "version": 1,
                "operations": [
                    {"kind": "drop_columns", "columns": ["missing"]}
                ],
            },
        }
    )
    app, _ = _app(tmp_path, monkeypatch, invalid)
    with TestClient(app) as client:
        response = _plan(client, _upload(client))

    assert response.status_code == 422
    assert response.json()["error"] == "ai_plan_unusable"


def test_plan_endpoint_rejects_unknown_request_fields(tmp_path, monkeypatch) -> None:
    app, instances = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        response = _plan(client, _upload(client), unexpected="value")

    assert response.status_code == 422
    assert instances[0].calls == []


def test_plan_endpoint_requires_ai_to_be_enabled(tmp_path, monkeypatch) -> None:
    app, instances = _app(tmp_path, monkeypatch, ai_enabled=False)
    with TestClient(app) as client:
        response = _plan(client, _upload(client))

    assert response.status_code == 503
    assert response.json()["error"] == "ai_disabled"
    assert instances == []


def test_plan_endpoint_creates_no_dataset_version(tmp_path, monkeypatch) -> None:
    app, _ = _app(tmp_path, monkeypatch)
    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = _plan(client, dataset_id)
        versions = client.get(f"/datasets/{dataset_id}/versions")

    assert response.status_code == 200
    assert versions.status_code == 200
    assert len(versions.json()["versions"]) == 1
