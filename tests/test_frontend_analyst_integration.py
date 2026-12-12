"""End-to-end: the real ``/ask`` pipeline behind the real frontend client.

This is the test that proves the frontend's assumptions about ``/ask`` are
correct, rather than restating them. It builds the actual FastAPI app, uploads a
real CSV through the real API, and drives ``ApiClient.ask_dataset`` against it
over an in-process transport.

The model provider is the only fake: it returns a fixed, valid plan. Everything
else — routing, plan validation, DuckDB execution, result projection, claim
validation, explanation rendering — is the production code path.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

import datapilot.api.app as app_module
from datapilot.ai.provider import ProviderResult
from datapilot.core.settings import Settings
from frontend.api_client import ApiClient, AskAnswer

CSV = b"region,amount\nnorth,10.5\nsouth,5.0\nnorth,4.5\n"

_PLAN = {
    "status": "planned",
    "plan": {
        "operation": "count_rows",
        "column": None,
        "aggregations": [],
        "group_by": [],
        "date_grouping": None,
        "filters": [],
        "sort": [],
        "limit": 100,
    },
}


class _FixedPlanProvider:
    """Stands in for the model only; the deterministic pipeline is real."""

    def __init__(self, **_kwargs: object) -> None:
        self.calls = 0

    def complete(self, *, system: str, user: str, max_output_tokens: int):
        self.calls += 1
        return ProviderResult(content=json.dumps(_PLAN), model="test-model")

    def close(self) -> None:
        pass


@pytest.fixture()
def asked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Yield (client, dataset_id) wired to a real app with a fake provider."""

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", _FixedPlanProvider)
    settings = Settings(
        dataset_storage_dir=tmp_path / "sessions",
        ai_enabled=True,
        openai_api_key="test-key",
        ai_model="deepseek/deepseek-v4.1-flash-1017-free",
    )
    app = app_module.create_app(settings)

    with TestClient(app) as transport_client:

        def handler(request: httpx.Request) -> httpx.Response:
            upstream = transport_client.request(
                request.method,
                request.url.path,
                content=request.content,
                headers={"content-type": request.headers.get("content-type", "")},
            )
            return httpx.Response(upstream.status_code, content=upstream.content)

        client = ApiClient(
            "http://backend.test", transport=httpx.MockTransport(handler)
        )
        uploaded = client.upload_dataset("sales.csv", CSV)
        yield client, uploaded.dataset_id
        client.close()


def test_ask_returns_an_answered_envelope_with_a_real_result(asked) -> None:
    client, dataset_id = asked

    answer = client.ask_dataset(dataset_id, "how many rows are there?")

    assert isinstance(answer, AskAnswer)
    assert answer.answered is True
    assert answer.analysis is not None
    assert answer.explanation is not None

    # The number comes from DuckDB over the uploaded file, not from the model.
    assert answer.analysis.operation == "count_rows"
    assert answer.analysis.source_row_count == 3
    assert answer.analysis.matched_row_count == 3
    assert answer.analysis.rows == ({"row_count": 3},)

    assert answer.explanation.verified is True
    assert answer.explanation.source in {"ai_assisted", "deterministic_fallback"}
    assert answer.explanation.text.strip()


def test_ask_reports_computation_evidence(asked) -> None:
    client, dataset_id = asked

    answer = client.ask_dataset(dataset_id, "how many rows are there?")

    assert answer.analysis is not None
    assert answer.analysis.evidence
    assert any("no language model" in item.lower() for item in answer.analysis.evidence)


def test_ask_accepts_a_question_and_keeps_the_dataset_active(asked) -> None:
    """Asking must not disturb the session-only dataset lifecycle."""

    client, dataset_id = asked

    client.ask_dataset(dataset_id, "how many rows are there?")
    # A second question reuses the same session, proving nothing was consumed.
    again = client.ask_dataset(dataset_id, "how many rows are there?")

    assert again.answered is True


def test_ask_on_an_unknown_dataset_is_a_clean_404(asked) -> None:
    from frontend.errors import ErrorKind, FrontendError

    client, _dataset_id = asked

    with pytest.raises(FrontendError) as excinfo:
        client.ask_dataset("f" * 32, "how many rows are there?")

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 404
    assert excinfo.value.code == "dataset_not_found"


def test_ask_with_a_blank_question_is_refused_before_the_backend(asked) -> None:
    client, dataset_id = asked

    with pytest.raises(ValueError):
        client.ask_dataset(dataset_id, "   ")
