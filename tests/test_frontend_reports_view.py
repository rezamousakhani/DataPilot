"""Reports page: generation, download, state, and error handling."""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import DatasetMetadata, ReportDownload
from frontend.errors import ErrorKind, FrontendError
from frontend.views import reports

DATASET_ID = "a" * 32
OTHER_ID = "b" * 32
SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import reports\n"
    "reports.render()\n"
)


def _metadata(dataset_id: str = DATASET_ID) -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=dataset_id,
        filename="sales.csv",
        file_type="csv",
        row_count=182,
        column_count=11,
        columns=(),
        created_at="2026-12-17T15:00:00+00:00",
        expires_at="2026-12-17T16:00:00+00:00",
    )


def _download(dataset_id: str = DATASET_ID) -> ReportDownload:
    return ReportDownload(
        dataset_id=dataset_id,
        filename="sales-report.pdf",
        media_type="application/pdf",
        data=b"%PDF-1.4\ntest report\n",
        content_length=20480,
        page_count=4,
        sections=("cover", "executive_summary", "dataset", "insights"),
    )


class _FakeClient:
    def __init__(
        self,
        *,
        download: ReportDownload | None = None,
        error: FrontendError | None = None,
    ) -> None:
        self._download = download or _download()
        self._error = error
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.closed = 0

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed += 1

    def generate_report_pdf(
        self,
        dataset_id: str,
        payload: dict[str, Any],
    ) -> ReportDownload:
        self.calls.append((dataset_id, dict(payload)))
        if self._error is not None:
            raise self._error
        return self._download


def _render(
    client: _FakeClient,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_dataset: bool = True,
) -> AppTest:
    monkeypatch.setattr(reports, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    if with_dataset:
        app.session_state[state_module.DATASET_ID] = DATASET_ID
        app.session_state[state_module.DATASET_METADATA] = _metadata()
    return app.run()


def _click_generate(app: AppTest) -> None:
    button = next(
        item for item in app.button if item.label == "Generate PDF report"
    )
    button.click()
    app.run()


def test_reports_page_shows_empty_state_without_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch, with_dataset=False)

    assert list(app.exception) == []
    assert any("No dataset is active" in item.value for item in app.info)
    assert client.calls == []


def test_reports_page_does_not_generate_on_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    assert list(app.exception) == []
    assert app.title[0].value == "Reports"
    assert any("sales.csv" in item.value for item in app.caption)
    assert client.calls == []


def test_reports_page_generates_with_privacy_safe_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)
    app.text_input[0].set_value("Quarterly report")
    _click_generate(app)

    assert list(app.exception) == []
    assert len(client.calls) == 1
    dataset_id, payload = client.calls[0]
    assert dataset_id == DATASET_ID
    assert payload["title"] == "Quarterly report"
    assert payload["include_data_quality"] is True
    assert payload["include_descriptive_metrics"] is True
    assert payload["include_insights"] is True
    assert payload["include_ai_narrative"] is False
    assert payload["include_text_values"] is False
    assert "analyses" not in payload
    assert any("Report ready" == item.value for item in app.subheader)
    assert any(
        item.label == "Download PDF report"
        for item in app.get("download_button")
    )
    assert "4" in [item.value for item in app.metric]


def test_reports_page_includes_saved_plan_without_results(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plan = {
        "operation": "group_by",
        "group_by": ["region"],
        "aggregations": [{"function": "sum", "column": "amount"}],
    }
    client = _FakeClient()
    monkeypatch.setattr(reports, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    app.session_state[state_module.PLAN_BUILDER_RESULT] = {
        "dataset_id": DATASET_ID,
        "plan": plan,
    }
    app.run()
    app.selectbox[0].set_value("Latest Plan Builder plan")
    _click_generate(app)

    assert client.calls[0][1]["analyses"] == [{"plan": plan}]
    assert "rows" not in client.calls[0][1]


def test_reports_page_shows_safe_error_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        error=FrontendError(
            ErrorKind.HTTP,
            status_code=500,
            code="report_generation_failed",
            detail="PRIVATE_RENDER_DETAIL",
        )
    )
    app = _render(client, monkeypatch)
    _click_generate(app)

    assert list(app.exception) == []
    assert any("report could not be generated" in item.value.lower() for item in app.error)
    assert "PRIVATE_RENDER_DETAIL" not in " ".join(
        item.value for item in app.error
    )
    assert not any(
        item.label == "Download PDF report"
        for item in app.get("download_button")
    )


def test_reports_page_clears_stale_output_on_dataset_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)
    _click_generate(app)
    assert any(
        item.label == "Download PDF report"
        for item in app.get("download_button")
    )

    app.session_state[state_module.DATASET_ID] = OTHER_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata(OTHER_ID)
    app.run()

    assert list(app.exception) == []
    assert len(client.calls) == 1
    assert not any(
        item.label == "Download PDF report"
        for item in app.get("download_button")
    )
    assert not any("Report ready" == item.value for item in app.subheader)


def test_report_state_is_dataset_scoped_and_reset_with_dataset() -> None:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    assert store[state_module.REPORT] is None
    assert state_module.REPORT in state_module.ACTIVE_DATASET_KEYS
