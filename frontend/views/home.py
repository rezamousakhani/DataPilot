"""Home view: product identity, guided start, and backend connectivity.

The page must render even when the backend is down, so every failure is turned
into a status value rather than an exception. Nothing here reads a dataset or
calls a model; the only backend interaction is ``GET /health``.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from frontend import history as history_module
from frontend import navigation
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import ApiClient, DatasetMetadata
from frontend.errors import ErrorKind, FrontendError, describe_error

START_COMMAND = (
    "python -m uvicorn datapilot.api.app:app --host 127.0.0.1 --port 8000"
)


@dataclass(frozen=True, slots=True)
class BackendStatus:
    """The result of one health check, in a form a view can render."""

    connected: bool
    message: str
    kind: ErrorKind | None = None
    base_url: str | None = None


def check_backend(client: ApiClient) -> BackendStatus:
    """Probe ``/health`` and describe the outcome without raising."""

    try:
        health = client.health()
    except FrontendError as error:
        return BackendStatus(
            connected=False,
            message=describe_error(error),
            kind=error.kind,
            base_url=None if error.kind is ErrorKind.CONFIGURATION else client.base_url,
        )
    except Exception:
        # A bug in a view must not take the page down with a traceback.
        return BackendStatus(
            connected=False,
            message="Something went wrong while contacting the backend.",
            kind=None,
            base_url=client.base_url,
        )
    return BackendStatus(
        connected=True,
        message=f"Connected to {health.service}.",
        base_url=client.base_url,
    )


def current_status() -> BackendStatus:
    """Check the backend using the configured URL, one client per check."""

    try:
        with ApiClient() as client:
            return check_backend(client)
    except FrontendError as error:
        return BackendStatus(
            connected=False,
            message=describe_error(error),
            kind=error.kind,
            base_url=None,
        )


def _render_how_it_works() -> None:
    """Three short steps so a first-time visitor knows where to begin."""

    st.subheader("How it works")
    load, inspect, ask = st.columns(3)
    load.markdown(
        "**1. Load data**\n\nPick one of the sample datasets or upload your "
        "own CSV or Excel file."
    )
    inspect.markdown(
        "**2. Inspect, prepare, and discover**\n\nExplore columns, review "
        "quality, preview cleaning steps, and read automatic insights."
    )
    ask.markdown(
        "**3. Analyse**\n\nRun guided deterministic questions without an AI "
        "key, or ask your own question in plain language when AI is enabled."
    )


def _render_start_links() -> None:
    navigation.page_link(
        "dataset",
        label="Open the Dataset page to load a sample or upload a file",
        icon="📁",
    )


def _render_workspace() -> None:
    """Summarise what this session already has, without duplicating a page."""

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)

    if isinstance(metadata, DatasetMetadata) and isinstance(dataset_id, str):
        st.success(f"{metadata.filename} is loaded.")
        rows, columns = st.columns(2)
        rows.metric("Rows", f"{metadata.row_count:,}")
        columns.metric("Columns", f"{metadata.column_count:,}")
        st.caption(
            "Use the Explorer page to inspect the columns and sample rows, the "
            "Prepare page to clean and version it, Insights to review automatic "
            "findings, or the Analyst page to ask a question about it."
        )
        navigation.page_link("explorer", label="Inspect the data", icon="🔍")
        navigation.page_link(
            "prepare", label="Review quality and prepare", icon="🧹"
        )
        navigation.page_link("insights", label="View automatic insights", icon="💡")
        navigation.page_link("reports", label="Generate a PDF report", icon="📄")
        navigation.page_link("analyst", label="Open the Analyst", icon="💬")
    else:
        st.info(
            "No dataset is loaded yet. Start on the Dataset page to load a "
            "sample dataset or upload a CSV or Excel file."
        )
        titles = ", ".join(sample.title for sample in samples_module.SAMPLE_DATASETS)
        st.caption(
            f"Ready-to-use synthetic samples: {titles}. They load through the "
            "same upload API as your own file."
        )
        _render_start_links()

    entries = history_module.valid_entries(
        st.session_state.get(state_module.ANALYSIS_HISTORY)
    )
    if entries:
        noun = "analysis" if len(entries) == 1 else "analyses"
        st.caption(f"{len(entries)} recorded {noun} this session — see History.")
        navigation.page_link("history", label="View recorded analyses", icon="🕘")


def render() -> None:
    """Render the home page."""

    st.title("DataPilot")
    st.caption("Turn business data into clear decisions.")
    st.write(
        "Upload a CSV or Excel dataset, review its quality, prepare a cleaned "
        "version, and ask questions in plain language. Every number is "
        "computed by a deterministic backend engine, and AI explanations are "
        "validated against the computed result."
    )
    _render_how_it_works()

    st.divider()
    st.subheader("Workspace")
    _render_workspace()

    st.divider()
    st.subheader("Backend status")
    status = current_status()

    if status.connected:
        st.success(status.message)
    else:
        st.error(status.message)
        st.write(
            "Start the API in another terminal, then reload this page. The "
            "frontend and the backend are separate processes."
        )
        st.code(START_COMMAND, language="bash")

    if status.base_url:
        st.caption(f"Backend URL: {status.base_url}")
