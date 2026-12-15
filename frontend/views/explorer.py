"""Data Explorer: inspect the active dataset's shape and a bounded preview.

Everything on this page comes from the backend. The view asks for a preview and
a schema, renders both verbatim, and never recomputes, summarises, or reorders a
value: the backend already decided the page size and made every cell JSON-safe.

There is deliberately no pagination control. ``GET /datasets/{id}/preview`` is
``frame.head(limit)`` with no offset or cursor, so offering "next page" would
promise a capability the API does not have.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from frontend import navigation
from frontend import state as state_module
from frontend.api_client import (
    PREVIEW_MAX_LIMIT,
    PREVIEW_MIN_LIMIT,
    ApiClient,
    DatasetMetadata,
    DatasetPreview,
    DatasetSchema,
)
from frontend.errors import FrontendError, describe_api_error

#: The row counts offered in the selector. All are inside the endpoint's
#: ``ge=1, le=100`` range, so no option can be rejected for its own limit.
PREVIEW_LIMIT_OPTIONS: tuple[int, ...] = (10, 20, 50, 100)

_KIND_LABELS = {
    "numeric": "Numeric",
    "datetime": "Date/time",
    "boolean": "Boolean",
    "string": "Text",
}


@dataclass(frozen=True, slots=True)
class ExplorerData:
    """Both backend responses the page needs, in a form a view can render."""

    preview: DatasetPreview
    schema: DatasetSchema


def load_explorer(
    client: ApiClient,
    dataset_id: str,
    limit: int,
) -> ExplorerData:
    """Fetch the preview and the schema for one dataset.

    Raises :class:`FrontendError` on any failure. The caller decides how to
    present it, so this function stays free of Streamlit calls.
    """

    preview = client.get_preview(dataset_id, limit=limit)
    schema = client.get_schema(dataset_id)
    return ExplorerData(preview=preview, schema=schema)


def _render_dataset_summary(metadata: DatasetMetadata) -> None:
    st.subheader(metadata.filename)
    rows, columns, file_type = st.columns(3)
    rows.metric("Rows", f"{metadata.row_count:,}")
    columns.metric("Columns", f"{metadata.column_count:,}")
    file_type.metric("Format", metadata.file_type.upper())


def _render_schema(schema: DatasetSchema) -> None:
    st.subheader("Schema")
    st.caption(
        "Column kinds as the backend reports them. These are the columns an "
        "analysis can refer to."
    )
    st.dataframe(
        [
            {
                "Column": column.name,
                "Kind": _KIND_LABELS.get(column.kind, column.kind),
            }
            for column in schema.columns
        ],
        hide_index=True,
    )


def _render_preview(preview: DatasetPreview, total_rows: int) -> None:
    st.subheader("Preview")

    if not preview.columns:
        st.info("This dataset reports no columns, so there is nothing to preview.")
        return
    if preview.returned_rows == 0:
        st.info("This dataset has no rows to preview.")
        return

    # ``columns`` is the backend's column order; keep it rather than relying on
    # the key order of each row object.
    table = [
        {column: row.get(column) for column in preview.columns}
        for row in preview.rows
    ]
    st.dataframe(table, hide_index=True)

    shown = preview.returned_rows
    if shown < total_rows:
        st.caption(f"Showing the first {shown:,} of {total_rows:,} rows.")
    else:
        st.caption(f"Showing all {shown:,} rows.")


def _render_empty() -> None:
    st.title("Data Explorer")
    st.caption("Inspect the columns and sample rows of the active dataset.")
    st.info(
        "No dataset is active. Load a sample dataset or upload a CSV or Excel "
        "file on the Dataset page to explore it here."
    )
    navigation.page_link(
        "dataset", label="Go to the Dataset page", icon="📁"
    )


def render() -> None:
    """Render the Data Explorer page."""

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)
    if not isinstance(metadata, DatasetMetadata) or not isinstance(dataset_id, str):
        _render_empty()
        return

    st.title("Data Explorer")
    st.caption("Inspect the columns and sample rows of the active dataset.")

    limit = st.selectbox(
        "Rows to preview",
        options=PREVIEW_LIMIT_OPTIONS,
        key=state_module.EXPLORER_LIMIT,
        help="The backend returns the first N rows. There is no page offset.",
    )
    bounded = max(PREVIEW_MIN_LIMIT, min(PREVIEW_MAX_LIMIT, int(limit)))

    try:
        with st.spinner("Loading preview..."):
            with ApiClient() as client:
                data = load_explorer(client, dataset_id, bounded)
    except FrontendError as error:
        st.error(describe_api_error(error))
        st.write(
            "The preview could not be loaded. The dataset may have expired, or "
            "the backend may be unavailable."
        )
        return

    _render_dataset_summary(metadata)
    st.caption(
        "Cleaning this dataset and managing its versions happens on the "
        "Prepare page."
    )
    navigation.page_link(
        "prepare", label="Review quality and prepare this dataset", icon="🧹"
    )
    navigation.page_link(
        "analyst", label="Ask a question about this dataset", icon="💬"
    )
    st.divider()
    _render_schema(data.schema)
    st.divider()
    _render_preview(data.preview, metadata.row_count)
