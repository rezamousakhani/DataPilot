"""Reports page: generate and download a backend-composed PDF report.

The page sends only declarative report options and optional saved analysis
plans. The backend composes and renders everything; this view never computes a
metric, reads dataset rows, or sends precomputed results.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from frontend import navigation
from frontend import state as state_module
from frontend.api_client import ApiClient, DatasetMetadata, ReportDownload
from frontend.errors import FrontendError, describe_api_error

_REPORT_FORM_KEY = f"{state_module.STATE_PREFIX}report_form"


def _render_empty() -> None:
    st.title("Reports")
    st.caption("Generate a professional PDF report from the active dataset.")
    st.info(
        "No dataset is active. Load a sample dataset or upload a CSV or Excel "
        "file on the Dataset page first."
    )
    navigation.page_link("dataset", label="Go to the Dataset page", icon="📁")


def _stored_report(dataset_id: str) -> dict[str, Any] | None:
    record = st.session_state.get(state_module.REPORT)
    if not isinstance(record, dict) or record.get("dataset_id") != dataset_id:
        return None
    return record


def _store_report(
    dataset_id: str,
    *,
    download: ReportDownload | None = None,
    error: str | None = None,
) -> None:
    st.session_state[state_module.REPORT] = {
        "dataset_id": dataset_id,
        "download": download,
        "error": error,
    }


def _plan_options(dataset_id: str) -> list[tuple[str, dict[str, Any]]]:
    """Return saved deterministic plans that are safe to re-execute."""

    options: list[tuple[str, dict[str, Any]]] = []
    for key, label in (
        (state_module.PLAN_BUILDER_RESULT, "Latest Plan Builder plan"),
        (state_module.DEMO_RESULT, "Latest deterministic demo plan"),
    ):
        stored = st.session_state.get(key)
        if not isinstance(stored, dict) or stored.get("dataset_id") != dataset_id:
            continue
        plan = stored.get("plan")
        if isinstance(plan, dict) and plan:
            options.append((label, plan))
    return options


def _report_payload(
    *,
    title: str,
    include_quality: bool,
    include_descriptive: bool,
    include_insights: bool,
    include_ai_narrative: bool,
    include_text_values: bool,
    plan: dict[str, Any] | None,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "include_data_quality": include_quality,
        "include_descriptive_metrics": include_descriptive,
        "include_insights": include_insights,
        "include_ai_narrative": include_ai_narrative,
        "include_text_values": include_text_values,
    }
    if title.strip():
        payload["title"] = title.strip()
    if plan is not None:
        payload["analyses"] = [{"plan": plan}]
    return payload


def _render_stored(dataset_id: str) -> None:
    stored = _stored_report(dataset_id)
    if stored is None:
        return
    error = stored.get("error")
    if isinstance(error, str) and error:
        st.error(error)
        return
    download = stored.get("download")
    if not isinstance(download, ReportDownload):
        return

    st.subheader("Report ready")
    st.success("Your PDF report was generated from verified backend results.")
    page_count = download.page_count
    pages = str(page_count) if page_count is not None else "unknown"
    metrics = st.columns(3)
    metrics[0].metric("Pages", pages)
    metrics[1].metric("Size", f"{download.content_length / 1024:.1f} KB")
    metrics[2].metric("Sections", str(len(download.sections)))
    st.caption(f"Filename: {download.filename}")
    if download.sections:
        st.caption("Included sections: " + ", ".join(download.sections))
    st.download_button(
        "Download PDF report",
        data=download.data,
        file_name=download.filename,
        mime=download.media_type,
        key=f"{state_module.STATE_PREFIX}report_download",
    )


def render() -> None:
    """Render the Reports page."""

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)
    if not isinstance(metadata, DatasetMetadata) or not isinstance(dataset_id, str):
        _render_empty()
        return

    st.title("Reports")
    st.caption(
        "Generate a bounded, evidence-backed PDF report. Every metric is "
        "computed by the backend; AI narrative is optional."
    )
    st.caption(f"Dataset: {metadata.filename}")
    rows, columns = st.columns(2)
    rows.metric("Rows", f"{metadata.row_count:,}")
    columns.metric("Columns", f"{metadata.column_count:,}")

    plans = _plan_options(dataset_id)
    plan_labels = ["None"] + [label for label, _plan in plans]
    plan_by_label = {label: plan for label, plan in plans}

    with st.form(_REPORT_FORM_KEY):
        title = st.text_input(
            "Report title (optional)",
            max_chars=160,
            key=f"{state_module.STATE_PREFIX}report_title",
        )
        st.caption(
            "Unchecked sections are omitted from the PDF. Unavailable sections "
            "are stated in the report's methodology."
        )
        include_quality = st.checkbox(
            "Data quality",
            value=True,
            key=f"{state_module.STATE_PREFIX}report_quality",
        )
        include_descriptive = st.checkbox(
            "Descriptive statistics",
            value=True,
            key=f"{state_module.STATE_PREFIX}report_descriptive",
        )
        include_insights = st.checkbox(
            "Automatic insights",
            value=True,
            key=f"{state_module.STATE_PREFIX}report_insights",
        )
        include_ai_narrative = st.checkbox(
            "AI-assisted narrative",
            value=False,
            key=f"{state_module.STATE_PREFIX}report_ai_narrative",
        )
        include_text_values = st.checkbox(
            "Include bounded text values from verified results",
            value=False,
            key=f"{state_module.STATE_PREFIX}report_text_values",
        )
        st.caption(
            "Text values are redacted by default. AI narrative is optional; "
            "when unavailable, the PDF records that without failing."
        )
        plan_label = st.selectbox(
            "Include a saved deterministic analysis plan (optional)",
            options=plan_labels,
            key=f"{state_module.STATE_PREFIX}report_plan",
        )
        submitted = st.form_submit_button("Generate PDF report", type="primary")

    if submitted:
        _store_report(dataset_id, download=None, error=None)
        plan = plan_by_label.get(plan_label) if plan_label != "None" else None
        payload = _report_payload(
            title=title,
            include_quality=include_quality,
            include_descriptive=include_descriptive,
            include_insights=include_insights,
            include_ai_narrative=include_ai_narrative,
            include_text_values=include_text_values,
            plan=plan,
        )
        try:
            with st.spinner("Composing and rendering the PDF report..."):
                with ApiClient() as client:
                    download = client.generate_report_pdf(dataset_id, payload)
        except FrontendError as error:
            _store_report(dataset_id, error=describe_api_error(error))
        else:
            _store_report(dataset_id, download=download)
        st.rerun()

    _render_stored(dataset_id)
