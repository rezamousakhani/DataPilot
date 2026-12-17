"""Automatic Insights view: rendering, refresh, narrative, and error states."""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import (
    DatasetInsights,
    DatasetMetadata,
    Insight,
    InsightEvidence,
    InsightLimits,
    InsightNarrative,
    InsightNarrativeItem,
)
from frontend.errors import ErrorKind, FrontendError
from frontend.views import insights

DATASET_ID = "a" * 32
SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import insights\n"
    "insights.render()\n"
)


def _metadata(dataset_id: str = DATASET_ID, filename: str = "sales.csv") -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=dataset_id,
        filename=filename,
        file_type="csv",
        row_count=182,
        column_count=11,
        columns=(),
        created_at="2026-12-17T12:00:00+00:00",
        expires_at="2026-12-17T13:00:00+00:00",
    )


def _insights(dataset_id: str = DATASET_ID) -> DatasetInsights:
    return DatasetInsights(
        dataset_id=dataset_id,
        row_count=182,
        column_count=11,
        insights=(
            Insight(
                id="ins-0123456789ab",
                category="data_quality",
                kind="duplicate_rows",
                title="Duplicate rows detected",
                description="2 rows repeat an earlier row.",
                severity="medium",
                confidence="high",
                confidence_note="Exact duplicate count.",
                columns=(),
                evidence=(
                    InsightEvidence("duplicate_rows", 2),
                    InsightEvidence("duplicate_percentage", 1.1, "%"),
                ),
                sample_size=182,
                scope="All 182 rows",
                detection_method="Exact full-row duplicate comparison.",
                suggested_action="Review duplicates in Prepare.",
            ),
            Insight(
                id="ins-abcdef012345",
                category="business_insight",
                kind="top_performers",
                title="Top region by sales_amount total",
                description="South leads sales.",
                severity="high",
                confidence="medium",
                confidence_note="Grouped sum.",
                columns=("region", "sales_amount"),
                evidence=(InsightEvidence("top_group", "south"),),
                sample_size=180,
                scope="180 rows across 4 groups",
                detection_method="Grouped totals.",
                suggested_action="Investigate South.",
            ),
        ),
        limits=InsightLimits(20, 50, 15, False, False),
        limitations=("Insights are descriptive findings.",),
    )


def _narrative(source: str = "ai_assisted") -> InsightNarrative:
    return InsightNarrative(
        headline="Key findings",
        overview="Duplicate rows and a regional leader were found.",
        insights=(
            InsightNarrativeItem(
                insight_id="ins-0123456789ab",
                explanation="Duplicates may distort totals.",
                suggested_action="Review duplicates.",
            ),
        ),
        follow_up_questions=("Are duplicates expected?",),
        source=source,
        verified=True,
    )


class _FakeClient:
    def __init__(
        self,
        *,
        insights_result: DatasetInsights | None = None,
        insights_error: FrontendError | None = None,
        narrative: InsightNarrative | None = None,
        narrative_error: FrontendError | None = None,
    ) -> None:
        self._insights_result = insights_result or _insights()
        self._insights_error = insights_error
        self._narrative = narrative or _narrative()
        self._narrative_error = narrative_error
        self.insights_calls: list[str] = []
        self.narrative_calls: list[str] = []
        self.closed = 0

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed += 1

    def get_insights(self, dataset_id: str) -> DatasetInsights:
        self.insights_calls.append(dataset_id)
        if self._insights_error is not None:
            raise self._insights_error
        if self._insights_result.dataset_id != dataset_id:
            return DatasetInsights(
                dataset_id=dataset_id,
                row_count=1,
                column_count=1,
                insights=(),
                limits=self._insights_result.limits,
                limitations=("No insights for this dataset.",),
            )
        return self._insights_result

    def generate_insight_narrative(self, dataset_id: str) -> InsightNarrative:
        self.narrative_calls.append(dataset_id)
        if self._narrative_error is not None:
            raise self._narrative_error
        return self._narrative


def _render(
    client: _FakeClient,
    monkeypatch: pytest.MonkeyPatch,
    *,
    with_dataset: bool = True,
) -> AppTest:
    monkeypatch.setattr(insights, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    if with_dataset:
        app.session_state[state_module.DATASET_ID] = DATASET_ID
        app.session_state[state_module.DATASET_METADATA] = _metadata()
    return app.run()


def test_insights_page_shows_empty_state_without_a_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch, with_dataset=False)

    assert list(app.exception) == []
    assert app.title[0].value == "Automatic Insights"
    assert any("No dataset is active" in item.value for item in app.info)
    assert client.insights_calls == []


def test_insights_auto_load_and_render_grouped_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    assert list(app.exception) == []
    assert client.insights_calls == [DATASET_ID]
    subheaders = [item.value for item in app.subheader]
    assert "Data quality" in subheaders
    assert "Business insights" in subheaders
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Insights"] == "2"
    assert metrics["High severity"] == "1"
    assert metrics["Categories"] == "2"
    rendered = " ".join(
        [*(item.value for item in app.markdown), *(item.value for item in app.caption)]
    )
    assert "Duplicate rows detected" in rendered
    assert "Review duplicates in Prepare." in " ".join(
        item.value for item in app.info
    )
    assert "Insights are descriptive findings." in rendered
    assert len(app.dataframe) >= 2


def test_insights_refresh_clears_narrative_and_requests_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)
    narrative_button = next(
        button for button in app.button if button.label == "Generate AI narrative"
    )
    narrative_button.click().run()
    assert app.session_state[state_module.INSIGHT_NARRATIVE] is not None

    refresh = next(button for button in app.button if button.label == "Refresh insights")
    refresh.click().run()

    assert client.insights_calls == [DATASET_ID, DATASET_ID]
    assert app.session_state[state_module.INSIGHT_NARRATIVE] is None
    assert list(app.exception) == []


def test_insights_narrative_is_optional_and_displayed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)
    button = next(button for button in app.button if button.label == "Generate AI narrative")
    button.click().run()

    assert list(app.exception) == []
    assert client.narrative_calls == [DATASET_ID]
    assert "Narrative" in [item.value for item in app.subheader]
    rendered = " ".join(
        [*(item.value for item in app.markdown), *(item.value for item in app.caption)]
    )
    assert "Key findings" in rendered
    assert "Narrative written by the AI" in rendered
    assert "Are duplicates expected?" in " ".join(item.value for item in app.markdown)


def test_insights_ai_disabled_keeps_deterministic_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        narrative_error=FrontendError(
            ErrorKind.HTTP, status_code=503, code="ai_disabled"
        )
    )
    app = _render(client, monkeypatch)
    button = next(button for button in app.button if button.label == "Generate AI narrative")
    button.click().run()

    assert list(app.exception) == []
    assert any("AI narrative is not enabled" in item.value for item in app.info)
    rendered = " ".join(item.value for item in app.markdown)
    assert "Duplicate rows detected" in rendered


def test_insights_fetch_error_shows_safe_error_and_recovers_on_refresh(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        insights_error=FrontendError(ErrorKind.UNAVAILABLE, detail="PRIVATE_DETAIL")
    )
    app = _render(client, monkeypatch)

    assert list(app.exception) == []
    assert any("not reachable" in item.value for item in app.error)
    assert "PRIVATE_DETAIL" not in " ".join(item.value for item in app.error)

    client._insights_error = None
    refresh = next(button for button in app.button if button.label == "Refresh insights")
    refresh.click().run()

    assert list(app.exception) == []
    assert "Duplicate rows detected" in " ".join(item.value for item in app.markdown)


def test_insights_dataset_switch_hides_previous_findings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)
    assert "Duplicate rows detected" in " ".join(item.value for item in app.markdown)

    other_id = "b" * 32
    app.session_state[state_module.DATASET_ID] = other_id
    app.session_state[state_module.DATASET_METADATA] = _metadata(other_id, "other.csv")
    app.run()

    assert list(app.exception) == []
    assert client.insights_calls[-1] == other_id
    assert "Duplicate rows detected" not in " ".join(
        item.value for item in app.markdown
    )
    assert any("No strong insights" in item.value for item in app.info)


def test_insights_empty_state_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    empty = DatasetInsights(
        dataset_id=DATASET_ID,
        row_count=2,
        column_count=2,
        insights=(),
        limits=InsightLimits(20, 50, 15, False, False),
        limitations=("No strong insights were detected.",),
    )
    client = _FakeClient(insights_result=empty)
    app = _render(client, monkeypatch)

    assert list(app.exception) == []
    assert any("No strong insights" in item.value for item in app.info)
    assert len(app.dataframe) == 0
