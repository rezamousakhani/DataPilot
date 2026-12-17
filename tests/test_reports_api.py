"""Reports API: PDF generation, headers, errors, and lifecycle."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

import datapilot.api.app as app_module
from datapilot.ai.provider import ProviderResult
from datapilot.api.app import create_app
from datapilot.core.settings import Settings
from datapilot.reports.renderer import ReportRenderError

CSV = Path("samples/retail_sales.csv").read_bytes()


class FakeProvider:
    def __init__(self, content: str = "not json", **_kwargs: Any) -> None:
        self.content = content

    def complete(self, **_kwargs: Any) -> ProviderResult:
        return ProviderResult(content=self.content, model="m")

    def close(self) -> None:
        return None


def _client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **overrides: Any):
    values: dict[str, Any] = {
        "_env_file": None,
        "dataset_storage_dir": tmp_path / "sessions",
    }
    values.update(overrides)
    app = create_app(Settings(**values))
    return TestClient(app), app


def _upload(client: TestClient) -> str:
    response = client.post(
        "/datasets", files={"file": ("sales.csv", CSV, "text/csv")}
    )
    assert response.status_code == 201
    return response.json()["dataset_id"]


def test_report_pdf_success_headers_and_payload(tmp_path: Path, monkeypatch) -> None:
    client, _app = _client(tmp_path, monkeypatch)
    with client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json={"title": "Quarterly report", "include_insights": True},
        )

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content.startswith(b"%PDF-")
    assert response.headers["content-disposition"].startswith(
        'attachment; filename="sales-report.pdf"'
    )
    assert int(response.headers["content-length"]) == len(response.content)
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert int(response.headers["x-report-pages"]) >= 2
    assert "executive_summary" in response.headers["x-report-sections"]
    assert "cover" in response.headers["x-report-sections"]


def test_report_request_is_strict_and_invalid_plan_is_rejected(
    tmp_path: Path, monkeypatch
) -> None:
    client, _app = _client(tmp_path, monkeypatch)
    with client:
        dataset_id = _upload(client)
        invalid_request = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json={"title": "x", "PRIVATE_EXTRA_SENTINEL": "secret"},
        )
        invalid_plan = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json={
                "analyses": [
                    {"plan": {"operation": "sum", "column": "missing_column"}}
                ]
            },
        )

    assert invalid_request.status_code == 422
    assert "PRIVATE_EXTRA_SENTINEL" not in invalid_request.text
    assert invalid_plan.status_code == 400
    assert invalid_plan.json()["error"] == "invalid_analysis_plan"
    assert "SELECT" not in invalid_plan.json()["message"]
    assert "Traceback" not in invalid_plan.text


def test_report_missing_and_malformed_dataset_ids(tmp_path: Path, monkeypatch) -> None:
    client, _app = _client(tmp_path, monkeypatch)
    with client:
        missing = client.post("/datasets/" + "0" * 32 + "/reports/pdf", json={})
        malformed = client.post("/datasets/not-an-id/reports/pdf", json={})

    assert missing.status_code == 404
    assert missing.json()["error"] == "dataset_not_found"
    assert malformed.status_code == 400
    assert malformed.json()["error"] == "invalid_session_id"


def test_report_works_with_ai_disabled(tmp_path: Path, monkeypatch) -> None:
    client, _app = _client(tmp_path, monkeypatch)
    with client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json={"include_ai_narrative": True},
        )

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF-")


def test_report_narrative_failure_degrades_without_failing_report(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", FakeProvider)
    client, _app = _client(
        tmp_path,
        monkeypatch,
        ai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        ai_model="m",
    )
    with client:
        dataset_id = _upload(client)
        response = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json={"include_ai_narrative": True},
        )

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF-")


def test_renderer_failure_uses_safe_error(tmp_path: Path, monkeypatch) -> None:
    client, app = _client(tmp_path, monkeypatch)

    def fail(_report: Any) -> Any:
        raise ReportRenderError("PRIVATE_RENDER_DETAIL")

    with client:
        dataset_id = _upload(client)
        monkeypatch.setattr(app.state.report_renderer, "render", fail)
        response = client.post(f"/datasets/{dataset_id}/reports/pdf", json={})

    assert response.status_code == 500
    assert response.json()["error"] == "report_generation_failed"
    assert "PRIVATE_RENDER_DETAIL" not in response.text
    assert "Traceback" not in response.text


def test_existing_dataset_export_still_works(tmp_path: Path, monkeypatch) -> None:
    client, _app = _client(tmp_path, monkeypatch)
    with client:
        dataset_id = _upload(client)
        response = client.get(f"/datasets/{dataset_id}/export?format=csv")

    assert response.status_code == 200
    assert "text/csv" in response.headers["content-type"]
    assert response.content.startswith(b"order_id,")
