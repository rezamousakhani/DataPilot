"""Home view: product identity and backend connectivity.

The page must render even when the backend is down, so every failure is turned
into a status value rather than an exception. Nothing here reads a dataset or
calls a model; the only backend interaction is ``GET /health``.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from frontend import history as history_module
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
            "Prepare page to clean and version it, or the Analyst page to ask a "
            "question about it."
        )
    else:
        st.info(
            "No dataset is loaded yet. Start on the Dataset page to upload a "
            "CSV or Excel file."
        )

    entries = history_module.valid_entries(
        st.session_state.get(state_module.ANALYSIS_HISTORY)
    )
    if entries:
        noun = "analysis" if len(entries) == 1 else "analyses"
        st.caption(f"{len(entries)} recorded {noun} this session — see History.")


def render() -> None:
    """Render the home page."""

    st.title("DataPilot")
    st.caption("Turn business data into clear decisions.")
    st.write(
        "Upload a CSV or Excel dataset, ask a question in plain language, and "
        "receive a validated plan, a deterministic result, and an explanation "
        "built only from that result."
    )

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

    st.divider()
    st.subheader("Workspace")
    _render_workspace()
