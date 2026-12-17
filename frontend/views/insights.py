"""Automatic Insights page: deterministic findings plus optional AI narrative.

The backend computes every insight and evidence value. This view only requests
them, groups them by category, and renders them. AI narrative is optional; when
it is disabled or fails, the deterministic insights remain fully usable.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend import navigation
from frontend import state as state_module
from frontend.api_client import (
    ApiClient,
    DatasetInsights,
    DatasetMetadata,
    Insight,
    InsightNarrative,
    InsightNarrativeItem,
)
from frontend.errors import FrontendError, describe_api_error

_CATEGORY_ORDER = ("data_quality", "statistical_pattern", "business_insight")
_CATEGORY_LABELS = {
    "data_quality": "Data quality",
    "statistical_pattern": "Statistical patterns",
    "business_insight": "Business insights",
}
_SEVERITY_LABELS = {"high": "High", "medium": "Medium", "low": "Low"}
_SOURCE_CAPTIONS = {
    "ai_assisted": "Narrative written by the AI from the verified insights above.",
    "deterministic_fallback": (
        "Narrative rendered deterministically from the verified insights above."
    ),
}


def _stored_insights(dataset_id: str) -> dict[str, Any] | None:
    record = st.session_state.get(state_module.INSIGHTS)
    if not isinstance(record, dict) or record.get("dataset_id") != dataset_id:
        return None
    return record


def _store_insights(
    dataset_id: str,
    *,
    result: DatasetInsights | None,
    error: str | None,
) -> None:
    st.session_state[state_module.INSIGHTS] = {
        "dataset_id": dataset_id,
        "result": result,
        "error": error,
    }


def _stored_narrative(dataset_id: str) -> dict[str, Any] | None:
    record = st.session_state.get(state_module.INSIGHT_NARRATIVE)
    if not isinstance(record, dict) or record.get("dataset_id") != dataset_id:
        return None
    return record


def _store_narrative(
    dataset_id: str,
    *,
    narrative: InsightNarrative | None,
    error_code: str | None,
    error: str | None,
) -> None:
    st.session_state[state_module.INSIGHT_NARRATIVE] = {
        "dataset_id": dataset_id,
        "narrative": narrative,
        "error_code": error_code,
        "error": error,
    }


def _clear_narrative() -> None:
    st.session_state[state_module.INSIGHT_NARRATIVE] = None


def _fetch_insights(client: ApiClient, dataset_id: str) -> DatasetInsights | None:
    previous = _stored_insights(dataset_id)
    old_result = (
        previous.get("result")
        if isinstance(previous, dict) and isinstance(previous.get("result"), DatasetInsights)
        else None
    )
    try:
        with st.spinner("Discovering insights..."):
            result = client.get_insights(dataset_id)
    except FrontendError as error:
        _store_insights(
            dataset_id, result=old_result, error=describe_api_error(error)
        )
        return None
    _store_insights(dataset_id, result=result, error=None)
    _clear_narrative()
    return result


def _fetch_narrative(client: ApiClient, dataset_id: str) -> None:
    try:
        with st.spinner("Generating AI narrative..."):
            narrative = client.generate_insight_narrative(dataset_id)
    except FrontendError as error:
        _store_narrative(
            dataset_id,
            narrative=None,
            error_code=error.code,
            error=describe_api_error(error),
        )
        return
    _store_narrative(dataset_id, narrative=narrative, error_code=None, error=None)


def _evidence_rows(insight: Insight) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for item in insight.evidence:
        if item.value is None:
            value = "—"
        elif isinstance(item.value, float):
            value = f"{item.value:g}"
        else:
            value = str(item.value)
        rows.append(
            {
                "Metric": item.metric,
                "Value": value,
                "Unit": item.unit or "",
            }
        )
    return rows


def _render_insight(insight: Insight, narrative_item: InsightNarrativeItem | None) -> None:
    st.markdown(f"#### {insight.title}")
    st.caption(
        f"Severity: {_SEVERITY_LABELS.get(insight.severity, insight.severity)} · "
        f"Confidence: {_SEVERITY_LABELS.get(insight.confidence, insight.confidence)} · "
        f"Sample size: {insight.sample_size:,} · Scope: {insight.scope}"
    )
    st.write(insight.description)
    if insight.columns:
        st.caption("Columns: " + ", ".join(insight.columns))
    if insight.evidence:
        st.dataframe(_evidence_rows(insight), hide_index=True)
    st.caption(
        f"Method: {insight.detection_method} · Confidence basis: {insight.confidence_note}"
    )
    st.info(f"Suggested action: {insight.suggested_action}")
    if narrative_item is not None:
        st.write(f"**Narrative:** {narrative_item.explanation}")
        if narrative_item.suggested_action:
            st.caption(f"Narrative follow-up: {narrative_item.suggested_action}")


def _render_narrative(narrative: InsightNarrative) -> None:
    st.subheader("Narrative")
    st.caption(_SOURCE_CAPTIONS.get(narrative.source, "Verified narrative."))
    st.markdown(f"**{narrative.headline}**")
    st.write(narrative.overview)
    if narrative.follow_up_questions:
        st.caption("Suggested follow-up questions")
        for question in narrative.follow_up_questions:
            st.write(f"- {question}")


def _render_empty() -> None:
    st.title("Automatic Insights")
    st.caption("Discover useful patterns, anomalies, and data-quality findings.")
    st.info(
        "No dataset is active. Load a sample dataset or upload a CSV or Excel "
        "file on the Dataset page to generate automatic insights."
    )
    navigation.page_link("dataset", label="Go to the Dataset page", icon="📁")


def render() -> None:
    """Render the Automatic Insights page."""

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)
    if not isinstance(metadata, DatasetMetadata) or not isinstance(dataset_id, str):
        _render_empty()
        return

    st.title("Automatic Insights")
    st.caption("Deterministic, evidence-backed findings for the active dataset.")
    st.caption(f"Dataset: {metadata.filename}")

    with ApiClient() as client:
        record = _stored_insights(dataset_id)
        if record is None:
            _fetch_insights(client, dataset_id)
            record = _stored_insights(dataset_id)
        if record is None:
            record = {"dataset_id": dataset_id, "result": None, "error": None}

        refresh_col, narrative_col = st.columns(2)
        if refresh_col.button(
            "Refresh insights",
            key=f"{state_module.STATE_PREFIX}insights_refresh",
        ):
            _fetch_insights(client, dataset_id)
            record = _stored_insights(dataset_id) or record

        result = record.get("result")
        error = record.get("error")
        if isinstance(error, str) and error:
            st.error(error)

        if not isinstance(result, DatasetInsights):
            if not (isinstance(error, str) and error):
                st.info("Insights are not available for this dataset yet.")
            return

        if narrative_col.button(
            "Generate AI narrative",
            key=f"{state_module.STATE_PREFIX}insights_narrative",
        ):
            _fetch_narrative(client, dataset_id)

        metrics = st.columns(3)
        metrics[0].metric("Insights", f"{len(result.insights):,}")
        metrics[1].metric(
            "High severity",
            f"{sum(1 for item in result.insights if item.severity == 'high'):,}",
        )
        metrics[2].metric(
            "Categories",
            f"{len({item.category for item in result.insights}):,}",
        )

        narrative_record = _stored_narrative(dataset_id)
        narrative: InsightNarrative | None = None
        if narrative_record is not None:
            stored_narrative = narrative_record.get("narrative")
            if isinstance(stored_narrative, InsightNarrative):
                narrative = stored_narrative
                _render_narrative(narrative)
            else:
                narrative_error = narrative_record.get("error")
                if narrative_record.get("error_code") == "ai_disabled":
                    st.info(
                        "AI narrative is not enabled on this backend. "
                        "The deterministic insights below remain available."
                    )
                elif isinstance(narrative_error, str) and narrative_error:
                    st.error(narrative_error)

        narrative_items = (
            {item.insight_id: item for item in narrative.insights}
            if narrative is not None
            else {}
        )

        if result.limitations:
            st.caption("Limitations and bounds")
            for limitation in result.limitations:
                st.caption(f"- {limitation}")

        if not result.insights:
            st.info(
                "No strong insights were detected with the available columns and "
                "configured bounds."
            )
            navigation.page_link("explorer", label="Inspect the dataset columns", icon="🔍")
            return

        for category in _CATEGORY_ORDER:
            group = [item for item in result.insights if item.category == category]
            if not group:
                continue
            st.divider()
            st.subheader(_CATEGORY_LABELS[category])
            for insight in group:
                _render_insight(insight, narrative_items.get(insight.id))

        st.divider()
        navigation.page_link("explorer", label="Inspect the data", icon="🔍")
        navigation.page_link("prepare", label="Review quality and prepare", icon="🧹")
        navigation.page_link("reports", label="Generate a PDF report", icon="📄")
        navigation.page_link("analyst", label="Ask a follow-up in the Analyst", icon="💬")
