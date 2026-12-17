"""Home view and application shell without a live backend."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend.api_client import ApiClient
from frontend.errors import ErrorKind
from frontend.views import home

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _client(handler) -> ApiClient:
    return ApiClient("http://backend.test", transport=httpx.MockTransport(handler))


def test_check_backend_reports_a_healthy_backend() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "ok", "service": "datapilot"})

    with _client(handler) as client:
        status = home.check_backend(client)

    assert status.connected is True
    assert "datapilot" in status.message
    assert status.base_url == "http://backend.test"


def test_check_backend_reports_an_unavailable_backend() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _client(handler) as client:
        status = home.check_backend(client)

    assert status.connected is False
    assert status.kind is ErrorKind.UNAVAILABLE
    assert "not reachable" in status.message


def test_current_status_handles_invalid_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DATAPILOT_API_BASE_URL", "ftp://bad.example")

    status = home.current_status()

    assert status.connected is False
    assert status.kind is ErrorKind.CONFIGURATION
    # A URL that failed validation is never echoed back.
    assert status.base_url is None
    assert "ftp://bad.example" not in status.message


def _run_home() -> AppTest:
    """Execute the real home module inside a Streamlit test runtime."""

    return AppTest.from_string(
        "from frontend.views import home\nhome.render()\n"
    ).run()


def test_home_renders_when_the_backend_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        home,
        "current_status",
        lambda: home.BackendStatus(
            connected=False,
            message="The DataPilot backend is not reachable. Start the API and try again.",
            kind=ErrorKind.UNAVAILABLE,
            base_url="http://127.0.0.1:8000",
        ),
    )

    app = _run_home()

    assert list(app.exception) == []
    assert app.title[0].value == "DataPilot"
    assert any("not reachable" in error.value for error in app.error)


def test_home_renders_when_the_backend_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        home,
        "current_status",
        lambda: home.BackendStatus(
            connected=True,
            message="Connected to datapilot.",
            base_url="http://127.0.0.1:8000",
        ),
    )

    app = _run_home()

    assert list(app.exception) == []
    assert any("Connected" in success.value for success in app.success)


def test_application_module_imports_without_running_streamlit() -> None:
    import frontend.streamlit_app as entry

    assert callable(entry.main)
    assert callable(home.render)


def test_entry_point_runs_with_every_registered_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # An invalid URL keeps the health check off the network while the real
    # navigation still has to build every page.
    monkeypatch.setenv("DATAPILOT_API_BASE_URL", "ftp://bad.example")

    app = AppTest.from_file(
        str(PROJECT_ROOT / "frontend" / "streamlit_app.py"), default_timeout=20
    ).run()

    assert list(app.exception) == []
    assert app.title[0].value == "DataPilot"


def test_every_registered_page_has_a_unique_url_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two pages sharing a path makes navigation ambiguous.

    The navigation is built inside a real AppTest run, because ``st.navigation``
    needs a script run context.
    """

    import streamlit as st

    monkeypatch.setenv("DATAPILOT_API_BASE_URL", "ftp://bad.example")

    captured: dict[str, object] = {}
    real_navigation = st.navigation

    def spy(pages, *args, **kwargs):
        captured["pages"] = pages
        return real_navigation(pages, *args, **kwargs)

    monkeypatch.setattr(st, "navigation", spy)

    app = AppTest.from_string(
        "import frontend.streamlit_app as entry\nentry.main()\n",
        default_timeout=20,
    ).run()

    assert list(app.exception) == []
    pages = captured["pages"]
    paths = [page.url_path for page in pages]
    assert len(set(paths)) == len(paths), paths
    assert [page.title for page in pages] == [
        "Home",
        "Dataset",
        "Explorer",
        "Prepare",
        "Insights",
        "Reports",
        "Analyst",
        "History",
    ]
    # The default page's path is empty; the others are addressable by path.
    assert "prepare" in paths


# ---------------------------------------------------------------------------
# Workspace summary
# ---------------------------------------------------------------------------


def _active_metadata():
    from frontend.api_client import DatasetMetadata

    return DatasetMetadata(
        dataset_id="a" * 32,
        filename="sales.csv",
        file_type="csv",
        row_count=12,
        column_count=3,
        columns=(),
        created_at="2026-12-12T14:00:00+00:00",
        expires_at="2026-12-12T15:00:00+00:00",
    )


def _connected(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        home,
        "current_status",
        lambda: home.BackendStatus(
            connected=True,
            message="Connected to datapilot.",
            base_url="http://127.0.0.1:8000",
        ),
    )


def test_home_invites_an_upload_when_nothing_is_loaded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _connected(monkeypatch)

    app = _run_home()

    assert list(app.exception) == []
    assert any("No dataset is loaded yet" in info.value for info in app.info)
    # The Step 1 placeholder must not survive into the finished product.
    rendered = " ".join(
        item.value for item in [*app.info, *app.caption, *app.markdown]
    )
    assert "added in later steps" not in rendered


def test_home_summarises_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from frontend import state as state_module

    _connected(monkeypatch)
    app = AppTest.from_string("from frontend.views import home\nhome.render()\n")
    app.session_state[state_module.DATASET_ID] = "a" * 32
    app.session_state[state_module.DATASET_METADATA] = _active_metadata()
    app.run()

    assert list(app.exception) == []
    assert any("sales.csv is loaded" in item.value for item in app.success)
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics == {"Rows": "12", "Columns": "3"}


def test_home_reports_the_session_history_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from datetime import datetime, timezone

    from frontend import state as state_module
    from frontend.api_client import AskAnalysis, AskAnswer, AskExplanation
    from frontend.history import create_entry

    _connected(monkeypatch)
    answer = AskAnswer(
        status="answered",
        analysis=AskAnalysis(
            operation="count_rows",
            columns_used=(),
            group_by=(),
            filters_applied=(),
            source_row_count=2,
            matched_row_count=2,
            result_row_count=1,
            rows=({"row_count": 2},),
            truncated=False,
            row_limit=100,
            evidence=(),
            limitations=(),
        ),
        explanation=AskExplanation(
            text="Two rows.", source="ai_assisted", verified=True
        ),
    )
    entry = create_entry(
        dataset_id="a" * 32,
        dataset_filename="sales.csv",
        question="how many rows?",
        answer=answer,
        now=datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc),
    )
    app = AppTest.from_string("from frontend.views import home\nhome.render()\n")
    app.session_state[state_module.ANALYSIS_HISTORY] = [entry]
    app.run()

    captions = " ".join(item.value for item in app.caption)
    assert "1 recorded analysis" in captions
