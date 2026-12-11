"""HTTP contract tests for the AI planning endpoint and its lifespan."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import datapilot.api.app as app_module
from datapilot.ai.planning import PlanningService
from datapilot.ai.provider import ProviderResult
from datapilot.analysis.engine import AnalysisEngine
from datapilot.api.app import create_app
from datapilot.core.errors import AIProviderError, AITimeoutError, DatasetStorageError
from datapilot.core.settings import Settings
from datapilot.data.session_store import DatasetSessionStore

API_KEY = "sk-test-sentinel-7f31"
BASE_URL = "https://provider.test/v1"
MODEL = "gpt-test"
PLANNED = '{"status": "planned", "plan": {"operation": "count_rows"}}'
REASON_CODES = (
    "unsupported_operation",
    "ambiguous_question",
    "insufficient_dataset_context",
    "unsupported_data_type",
)
CSV = b"region,amount\nnorth,10.5\nsouth,5.0\n"


class _FakeProvider:
    """Deterministic stand-in with no network or HTTP client."""

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.calls: list[dict[str, Any]] = []
        self.content = PLANNED
        self.error: Exception | None = None
        self.entered: threading.Event | None = None
        self.release: threading.Event | None = None
        self.closed = 0

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        self.calls.append(
            {
                "system": system,
                "user": user,
                "max_output_tokens": max_output_tokens,
            }
        )
        if self.entered is not None:
            self.entered.set()
        if self.release is not None and not self.release.wait(timeout=10):
            raise AssertionError("Fake provider was never released.")
        if self.error is not None:
            raise self.error
        return ProviderResult(content=self.content, model=None)

    def close(self) -> None:
        self.closed += 1


def _settings(tmp_path: Any, *, ai_enabled: bool = True, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "dataset_storage_dir": tmp_path / "sessions",
        "ai_enabled": ai_enabled,
        "openai_api_key": SecretStr(API_KEY),
        "openai_base_url": BASE_URL,
        "ai_model": MODEL,
        "ai_timeout_seconds": 5.0,
    }
    values.update(overrides)
    return Settings(**values)


def _install_provider(
    monkeypatch: pytest.MonkeyPatch,
    instances: list[_FakeProvider],
    **behavior: Any,
) -> None:
    def factory(**kwargs: Any) -> _FakeProvider:
        provider = _FakeProvider(**kwargs)
        for name, value in behavior.items():
            setattr(provider, name, value)
        instances.append(provider)
        return provider

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", factory)


def _app(
    tmp_path: Any,
    monkeypatch: pytest.MonkeyPatch,
    instances: list[_FakeProvider],
    *,
    ai_enabled: bool = True,
    **settings_overrides: Any,
):
    _install_provider(monkeypatch, instances)
    return create_app(
        _settings(tmp_path, ai_enabled=ai_enabled, **settings_overrides)
    )


def _upload(client: TestClient) -> str:
    response = client.post(
        "/datasets", files={"file": ("s.csv", CSV, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def _ask(client: TestClient, dataset_id: str, question: str = "How many rows?"):
    return client.post(
        f"/datasets/{dataset_id}/plan", json={"question": question}
    )


# ---------------------------------------------------------------------------
# Lifespan and provider ownership
# ---------------------------------------------------------------------------


def test_ai_enabled_constructs_one_provider_and_service(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        assert len(instances) == 1
        provider = instances[0]
        assert provider.kwargs == {
            "base_url": BASE_URL,
            "api_key": API_KEY,
            "model": MODEL,
            "timeout_seconds": 5.0,
            "max_retries": 0,
        }
        assert isinstance(app.state.planning_service, PlanningService)
        assert provider.closed == 0
        assert client.get("/health").status_code == 200

    assert provider.closed == 1


def test_ai_disabled_constructs_no_provider(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(**_kwargs: Any) -> None:
        raise AssertionError("Provider must not be constructed when AI is disabled")

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", forbidden)
    app = create_app(_settings(tmp_path, ai_enabled=False))

    with TestClient(app):
        assert app.state.planning_service is None


def test_provider_is_closed_when_service_initialization_fails(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    _install_provider(monkeypatch, instances)

    def broken_service(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("service init failed")

    monkeypatch.setattr(app_module, "PlanningService", broken_service)
    app = create_app(_settings(tmp_path))

    with pytest.raises(RuntimeError, match="AI planning provider"):
        with TestClient(app):
            pass

    assert len(instances) == 1
    assert instances[0].closed == 1


def test_provider_construction_failure_aborts_startup_safely(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(**_kwargs: Any) -> None:
        raise ValueError(f"bad config with {API_KEY} at {BASE_URL}")

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", forbidden)
    app = create_app(_settings(tmp_path))

    with pytest.raises(RuntimeError) as excinfo:
        with TestClient(app):
            pass

    message = str(excinfo.value)
    assert "AI planning provider could not be initialized" in message
    assert API_KEY not in message
    assert BASE_URL not in message


def test_provider_is_closed_if_startup_cleanup_fails(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    def failing_cleanup(*_args: Any, **_kwargs: Any) -> None:
        raise RuntimeError("cleanup failed")

    monkeypatch.setattr(app_module, "_cleanup_in_thread", failing_cleanup)

    with pytest.raises(RuntimeError, match="Initial dataset session cleanup failed"):
        with TestClient(app):
            pass

    assert len(instances) == 1
    assert instances[0].closed == 1


# ---------------------------------------------------------------------------
# Endpoint behavior
# ---------------------------------------------------------------------------


def test_valid_planned_envelope_returns_200(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = _ask(client, dataset_id)

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "planned"
    assert body["plan"]["operation"] == "count_rows"
    assert len(instances[0].calls) == 1
    call = instances[0].calls[0]
    assert call["max_output_tokens"] == 800
    assert "How many rows?" in call["user"]


@pytest.mark.parametrize("reason_code", REASON_CODES)
def test_unsupported_envelope_returns_200(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, reason_code: str
) -> None:
    instances: list[_FakeProvider] = []
    content = f'{{"status": "unsupported", "reason_code": "{reason_code}"}}'
    _install_provider(monkeypatch, instances, content=content)
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        response = _ask(client, _upload(client))

    assert response.status_code == 200
    assert response.json() == {
        "status": "unsupported",
        "reason_code": reason_code,
    }


def test_ai_disabled_returns_503_before_dataset_loading(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    def forbidden(**_kwargs: Any) -> None:
        raise AssertionError("Provider must not be constructed")

    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", forbidden)
    client = TestClient(create_app(_settings(tmp_path, ai_enabled=False)))

    with client:
        # An invalid dataset ID must still yield ai_disabled: the service check
        # runs first, before the store validates anything.
        response = _ask(client, "not-a-dataset-id")

    assert response.status_code == 503
    assert response.json()["error"] == "ai_disabled"


def test_missing_dataset_returns_404_without_provider_call(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        response = _ask(client, "0" * 32)

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"
    assert instances[0].calls == []


def test_invalid_dataset_id_returns_400_without_provider_call(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        response = _ask(client, "not-a-dataset-id")

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_session_id"
    assert instances[0].calls == []


def test_provider_timeout_maps_to_504(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    message = "The model provider request timed out."
    _install_provider(monkeypatch, instances, error=AITimeoutError(message))
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        response = _ask(client, _upload(client))

    assert response.status_code == 504
    assert response.json() == {
        "error": "ai_timeout",
        "message": message,
    }


def test_provider_failure_maps_to_502(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    message = "The model provider request failed."
    _install_provider(monkeypatch, instances, error=AIProviderError(message))
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        response = _ask(client, _upload(client))

    assert response.status_code == 502
    assert response.json() == {
        "error": "ai_provider_error",
        "message": message,
    }


def test_malformed_provider_response_is_sanitized(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "RAW_MODEL_CONTENT_SENTINEL"
    instances: list[_FakeProvider] = []
    _install_provider(monkeypatch, instances, content=sentinel)
    app = create_app(_settings(tmp_path))

    with TestClient(app) as client:
        response = _ask(client, _upload(client))

    assert response.status_code == 502
    assert response.json()["error"] == "ai_response_invalid"
    assert sentinel not in response.text


@pytest.mark.parametrize("question", ["", "   ", "\t\n"])
def test_blank_question_maps_to_ai_request_error(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, question: str
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        response = _ask(client, _upload(client), question)

    assert response.status_code == 422
    assert response.json()["error"] == "ai_request_invalid"
    assert instances[0].calls == []


def test_question_over_configured_limit_maps_to_ai_request_error(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances, ai_max_question_chars=10)

    with TestClient(app) as client:
        response = _ask(client, _upload(client), "x" * 11)

    assert response.status_code == 422
    assert response.json()["error"] == "ai_request_invalid"
    assert instances[0].calls == []


def test_question_over_hard_limit_uses_sanitized_validation(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        response = _ask(client, _upload(client), "q" * 5001)

    assert response.status_code == 422
    body = response.json()
    assert body["error"] == "request_validation_failed"
    assert "q" * 5001 not in response.text
    assert instances[0].calls == []


def test_extra_request_fields_are_sanitized(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    sentinel = "PRIVATE_EXTRA_FIELD_SENTINEL"
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/plan",
            json={"question": "How many rows?", sentinel: "value"},
        )

    assert response.status_code == 422
    assert response.json()["error"] == "request_validation_failed"
    assert sentinel not in response.text
    assert instances[0].calls == []


def test_dataset_load_failure_prevents_provider_call(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    def failing_load(_self: DatasetSessionStore, _dataset_id: str) -> None:
        raise DatasetStorageError("private storage detail")

    monkeypatch.setattr(DatasetSessionStore, "load_dataset", failing_load)

    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = _ask(client, dataset_id)

    assert response.status_code == 500
    assert response.json()["error"] == "dataset_storage_error"
    assert instances[0].calls == []


# ---------------------------------------------------------------------------
# Execution boundary
# ---------------------------------------------------------------------------


def test_planning_never_executes_analysis(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)
    calls: list[Any] = []

    def forbidden(*args: Any, **kwargs: Any) -> None:
        calls.append((args, kwargs))
        raise AssertionError("AnalysisEngine.execute must not be called")

    monkeypatch.setattr(AnalysisEngine, "execute", forbidden)

    with TestClient(app) as client:
        response = _ask(client, _upload(client))

    assert response.status_code == 200
    assert calls == []


# ---------------------------------------------------------------------------
# Async behavior
# ---------------------------------------------------------------------------


def test_blocking_provider_does_not_block_event_loop(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    entered = threading.Event()
    release = threading.Event()
    instances: list[_FakeProvider] = []
    _install_provider(
        monkeypatch, instances, entered=entered, release=release
    )
    app = create_app(_settings(tmp_path))

    plan_result: dict[str, Any] = {}
    health_result: dict[str, Any] = {}
    plan_thread: threading.Thread | None = None
    health_thread: threading.Thread | None = None

    def run_plan() -> None:
        try:
            dataset_id = _upload(client)
            plan_result["response"] = _ask(client, dataset_id)
        except BaseException as exc:  # pragma: no cover - defensive for teardown
            plan_result["error"] = exc

    def run_health() -> None:
        try:
            health_result["response"] = client.get("/health")
        except BaseException as exc:  # pragma: no cover - defensive for teardown
            health_result["error"] = exc

    with TestClient(app) as client:
        try:
            plan_thread = threading.Thread(target=run_plan, daemon=True)
            plan_thread.start()
            assert entered.wait(timeout=5)

            health_thread = threading.Thread(target=run_health, daemon=True)
            health_thread.start()
            health_thread.join(timeout=3)
            assert not health_thread.is_alive(), "The event loop was blocked"
            assert "error" not in health_result
            assert health_result["response"].status_code == 200
            assert not release.is_set()
        finally:
            # Release before the TestClient portal shuts down, otherwise the
            # in-flight plan request would fail while its thread is still alive.
            release.set()
            for thread in (plan_thread, health_thread):
                if thread is not None:
                    thread.join(timeout=10)
                    assert not thread.is_alive()

    assert "error" not in plan_result
    assert plan_result["response"].status_code == 200
    assert len(instances[0].calls) == 1


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_existing_dataset_routes_still_work(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        dataset_id = _upload(client)
        schema = client.get(f"/datasets/{dataset_id}/schema")
        metadata = client.get(f"/datasets/{dataset_id}")

    assert schema.status_code == 200
    assert {column["name"] for column in schema.json()["columns"]} == {
        "region",
        "amount",
    }
    assert metadata.status_code == 200
    assert metadata.json()["dataset_id"] == dataset_id


def test_existing_analysis_route_still_works(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    instances: list[_FakeProvider] = []
    app = _app(tmp_path, monkeypatch, instances)

    with TestClient(app) as client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/analysis",
            json={"operation": "count_rows"},
        )

    assert response.status_code == 200
    assert response.json()["operation"] == "count_rows"
    assert instances[0].calls == []
