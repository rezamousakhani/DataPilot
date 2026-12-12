"""Dataset upload and removal.

The view is a thin shell over ``ApiClient``: the backend decides whether a file
is valid, what it contains, and when the dataset expires. This module only
moves bytes, records the returned metadata in session state, and renders it.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import datetime
from typing import Any

import streamlit as st

from frontend import state as state_module
from frontend.api_client import ApiClient, DatasetMetadata
from frontend.errors import FrontendError, describe_api_error


def upload_dataset(
    client: ApiClient,
    filename: str,
    content: bytes,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> DatasetMetadata:
    """Upload one file and make it the active dataset.

    State is written only after the backend accepts the file, so a failed
    upload leaves any previously active dataset untouched.
    """

    metadata = client.upload_dataset(filename, content)
    state_module.set_active_dataset(metadata.dataset_id, metadata, state)
    return metadata


def delete_active_dataset(
    client: ApiClient,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Delete the active dataset, then detach it from session state.

    The local state is cleared only after the backend confirms deletion, so a
    failed delete does not make the UI claim the dataset is gone.
    """

    target = st.session_state if state is None else state
    dataset_id = target.get(state_module.DATASET_ID)
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("there is no active dataset")
    client.delete_dataset(dataset_id)
    state_module.clear_active_dataset(target)


def _display_timestamp(value: str) -> str:
    """Render an ISO timestamp readably, falling back to the raw string."""

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _render_upload_form() -> None:
    # The uploader is deliberately outside a form: widgets inside a form do not
    # rerun the script, so a submit button cannot react to a chosen file. The
    # rotating key gives a fresh, empty uploader after a successful upload,
    # which prevents resubmitting the same file.
    nonce = st.session_state.get(state_module.UPLOAD_NONCE, 0)
    uploaded = st.file_uploader(
        "Choose a CSV or Excel file",
        type=["csv", "xlsx"],
        accept_multiple_files=False,
        help="The server validates the file and enforces its own size limit.",
        key=f"{state_module.STATE_PREFIX}upload_file_{nonce}",
    )
    submitted = st.button("Upload dataset", type="primary")

    if not submitted:
        return
    if uploaded is None:
        # A click with nothing chosen used to do nothing at all, which reads as
        # a broken button rather than a missing step.
        st.warning("Choose a CSV or Excel file first.")
        return

    try:
        with st.spinner("Uploading dataset..."):
            with ApiClient() as client:
                upload_dataset(client, uploaded.name, uploaded.getvalue())
    except FrontendError as error:
        st.error(describe_api_error(error))
        return

    st.session_state[state_module.UPLOAD_NONCE] = int(nonce) + 1
    st.rerun()


def _render_active_dataset() -> None:
    metadata = st.session_state.get(state_module.DATASET_METADATA)
    if not isinstance(metadata, DatasetMetadata):
        st.info("No dataset is active. Upload a CSV or Excel file to begin.")
        return

    st.subheader("Active dataset")
    st.success(f"{metadata.filename} is ready.")

    rows, columns, file_type = st.columns(3)
    rows.metric("Rows", f"{metadata.row_count:,}")
    columns.metric("Columns", f"{metadata.column_count:,}")
    file_type.metric("Format", metadata.file_type.upper())

    st.caption(
        f"Uploaded {_display_timestamp(metadata.created_at)} · "
        f"expires {_display_timestamp(metadata.expires_at)}"
    )

    with st.expander("Columns"):
        st.dataframe(
            [
                {"Column": column.name, "Type": column.data_type}
                for column in metadata.columns
            ],
            hide_index=True,
        )

    confirm = st.checkbox(
        "I understand this removes the dataset from the server.",
        key=state_module.CONFIRM_DELETE,
    )
    if st.button("Delete dataset", disabled=not confirm):
        try:
            with st.spinner("Deleting dataset..."):
                with ApiClient() as client:
                    delete_active_dataset(client)
        except FrontendError as error:
            st.error(describe_api_error(error))
        except ValueError:
            st.error("There is no active dataset to delete.")
        else:
            st.rerun()


def render() -> None:
    """Render the dataset page."""

    st.title("Dataset")
    st.caption(
        "Upload the file you want to analyse. Datasets are temporary and "
        "belong to this browser session."
    )

    _render_upload_form()
    st.divider()
    _render_active_dataset()
