"""Dataset upload, sample loading, snapshot download, and removal.

The view is a thin shell over ``ApiClient``: the backend decides whether a file
is valid, what it contains, and when the dataset expires. This module only
moves bytes, records the returned metadata in session state, and renders it.
Sample datasets travel through the same ``POST /datasets`` upload path as a
user's own file — there is no separate sample storage.
"""

from __future__ import annotations

from collections.abc import MutableMapping
from datetime import datetime
from typing import Any

import streamlit as st

from frontend import navigation
from frontend import sample_guidance as sample_guidance_module
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import (
    ApiClient,
    DatasetDownload,
    DatasetMetadata,
)
from frontend.errors import FrontendError, describe_api_error

_EXPORT_BUTTON_KEY = f"{state_module.STATE_PREFIX}prepare_dataset_download"
_EXPORT_DOWNLOAD_KEY = f"{state_module.STATE_PREFIX}dataset_download_button"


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


def load_sample(
    client: ApiClient,
    sample: samples_module.SampleDataset,
    *,
    state: MutableMapping[str, Any] | None = None,
) -> DatasetMetadata:
    """Upload one curated sample through the normal upload path and activate it.

    The sample is tagged with the dataset id the backend returned and recorded
    in verified lineage. Its guided plans are validated against the actual
    upload before any question is exposed, so Analyst only offers plans that
    fit this dataset.
    """

    metadata = upload_dataset(
        client, sample.filename, sample.content(), state=state
    )
    state_module.set_sample_lineage(
        metadata.dataset_id, sample.sample_id, state
    )
    guidance = sample_guidance_module.resolve(
        client, metadata.dataset_id, sample.sample_id
    )
    state_module.set_sample_guidance(guidance.as_dict(), state)
    if guidance.sample_id is None:
        state_module.clear_active_sample(state)
    else:
        state_module.set_active_sample(sample.sample_id, metadata.dataset_id, state)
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
    state_module.clear_sample_lineage(dataset_id, target)
    state_module.clear_active_dataset(target)


def _display_timestamp(value: str) -> str:
    """Render an ISO timestamp readably, falling back to the raw string."""

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    return parsed.strftime("%Y-%m-%d %H:%M UTC")


def _load_sample_click(sample: samples_module.SampleDataset) -> None:
    """Load one sample on click, reporting a safe failure instead of crashing."""

    try:
        with st.spinner(f"Loading {sample.title}..."):
            with ApiClient() as client:
                load_sample(client, sample)
    except FrontendError as error:
        st.error(describe_api_error(error))
        return
    except OSError:
        st.error("The sample file could not be read from this installation.")
        return

    st.session_state[state_module.UPLOAD_NONCE] = (
        int(st.session_state.get(state_module.UPLOAD_NONCE, 0)) + 1
    )
    st.rerun()


def _render_samples() -> None:
    """Offer the curated samples beside the upload form, not behind it."""

    st.subheader("Start with a sample dataset")
    st.caption(
        "Synthetic data loaded through the same upload API as your own file. "
        "Each sample includes guided questions for the Analyst."
    )

    active_id = st.session_state.get(state_module.DATASET_ID)
    active_sample = (
        state_module.active_sample_id(active_id)
        if isinstance(active_id, str)
        else None
    )

    columns = st.columns(len(samples_module.SAMPLE_DATASETS))
    for column, sample in zip(columns, samples_module.SAMPLE_DATASETS):
        with column:
            st.markdown(f"**{sample.title}**")
            st.write(sample.description)
            st.caption(
                f"{len(sample.questions)} guided questions · {sample.filename}"
            )
            if active_sample == sample.sample_id:
                st.success("Loaded as the active dataset.")
                st.button(
                    "Sample loaded",
                    key=f"{state_module.STATE_PREFIX}sample_{sample.sample_id}",
                    disabled=True,
                )
                continue
            if st.button(
                f"Load {sample.title}",
                key=f"{state_module.STATE_PREFIX}sample_{sample.sample_id}",
                type="secondary",
            ):
                _load_sample_click(sample)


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


def _render_download(metadata: DatasetMetadata) -> None:
    """Fetch the stored snapshot on request, then offer it as a download."""

    with st.expander("Download this dataset"):
        st.caption(
            "Download the stored snapshot as CSV or XLSX. The backend returns "
            "the canonical stored file; the dataset is not modified."
        )
        format_choice = st.selectbox(
            "Format",
            options=("csv", "xlsx"),
            key=state_module.EXPORT_FORMAT,
        )
        if st.button("Prepare download", key=_EXPORT_BUTTON_KEY):
            try:
                with st.spinner("Preparing download..."):
                    with ApiClient() as client:
                        download = client.download_dataset(
                            metadata.dataset_id, format_choice
                        )
            except FrontendError as error:
                st.error(describe_api_error(error))
            else:
                st.session_state[state_module.DATASET_EXPORT] = {
                    "dataset_id": metadata.dataset_id,
                    "file_format": format_choice,
                    "download": download,
                }
                st.rerun()

        stored = st.session_state.get(state_module.DATASET_EXPORT)
        if (
            isinstance(stored, dict)
            and stored.get("dataset_id") == metadata.dataset_id
            and stored.get("file_format") == format_choice
        ):
            download = stored.get("download")
            if isinstance(download, DatasetDownload):
                st.download_button(
                    f"Download {download.filename}",
                    data=download.data,
                    file_name=download.filename,
                    mime=download.media_type,
                    key=_EXPORT_DOWNLOAD_KEY,
                )


def _render_active_dataset() -> None:
    metadata = st.session_state.get(state_module.DATASET_METADATA)
    if not isinstance(metadata, DatasetMetadata):
        st.info(
            "No dataset is active. Load a sample above or upload a CSV or "
            "Excel file to begin."
        )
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

    navigation.page_link("explorer", label="Explore this dataset", icon="🔍")
    navigation.page_link(
        "prepare", label="Review quality and prepare", icon="🧹"
    )
    navigation.page_link("insights", label="View automatic insights", icon="💡")
    navigation.page_link("reports", label="Generate a PDF report", icon="📄")
    navigation.page_link("analyst", label="Analyse this dataset", icon="💬")

    _render_download(metadata)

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
        "Load a sample or upload your own file. Datasets are temporary and "
        "belong to this browser session."
    )

    _render_samples()
    st.divider()
    st.subheader("Upload your own file")
    _render_upload_form()
    st.divider()
    _render_active_dataset()
