"""History: revisit analyses recorded earlier in this browser session.

Every entry is a stored answered envelope. Selecting one renders that stored
result — it never calls the API, never re-runs the model, and never changes the
active dataset. The page is therefore a viewer, not a second Analyst: the live
result on the Analyst page and a recorded result here are labelled differently
on purpose.

History belongs to the session, not to the dataset: switching or deleting the
active dataset leaves it intact, and an entry whose dataset is no longer active
is still shown, clearly marked as a recording rather than a live answer.
"""

from __future__ import annotations

import streamlit as st

from frontend import history as history_module
from frontend import navigation
from frontend import state as state_module
from frontend.api_client import DatasetSchema
from frontend.results import render_result

_EMPTY_MESSAGE = (
    "No analyses have been recorded yet. Only AI Analyst (/ask) results are "
    "saved here; deterministic demo runs are not."
)


def _render_empty(raw: object) -> None:
    st.info(_EMPTY_MESSAGE)
    if isinstance(raw, (list, tuple)) and raw:
        st.warning(
            "Some recorded analyses could not be read and were ignored."
        )
    navigation.page_link("analyst", label="Open the Analyst", icon="💬")


def _schema_for(entry: history_module.HistoryEntry) -> DatasetSchema | None:
    """The cached schema, but only when it belongs to the entry's dataset."""

    cached = state_module.cached_schema(entry.dataset_id)
    return cached if isinstance(cached, DatasetSchema) else None


def _render_dataset_status(entry: history_module.HistoryEntry) -> None:
    """Say plainly whether the recorded dataset is still the active one."""

    active_id = st.session_state.get(state_module.DATASET_ID)
    if isinstance(active_id, str) and entry.dataset_id == active_id:
        st.caption(f"Dataset: {entry.dataset_filename} (active)")
        return
    st.warning(
        f"This result was computed from {entry.dataset_filename}, which is not "
        "the active dataset now, so it may have been deleted or expired. The "
        "recorded result is shown exactly as it was; nothing is re-run and the "
        "active dataset is unchanged."
    )


def _render_detail(entry: history_module.HistoryEntry) -> None:
    st.subheader("Recorded analysis")
    st.caption(f"Asked {history_module.format_timestamp(entry)}")
    st.info(
        "Historical result — recorded when this question was answered. "
        "Revisiting it does not run the analysis again."
    )
    _render_dataset_status(entry)
    render_result(
        entry.answer,
        question=entry.question,
        schema=_schema_for(entry),
        dataset_filename=entry.dataset_filename,
    )


def _render_clear_control(entry_count: int) -> None:
    """A deliberate, confirmed clear. Never a one-click destructive action."""

    st.divider()
    nonce = int(st.session_state.get(state_module.HISTORY_CLEAR_NONCE, 0))
    confirm = st.checkbox(
        f"I understand this clears all {entry_count} recorded analyses.",
        key=f"{state_module.STATE_PREFIX}history_clear_confirm_{nonce}",
    )
    if st.button("Clear history", disabled=not confirm):
        st.session_state[state_module.ANALYSIS_HISTORY] = []
        st.session_state[state_module.HISTORY_SELECTION] = None
        # Rotate so the confirmation checkbox comes back unchecked.
        st.session_state[state_module.HISTORY_CLEAR_NONCE] = nonce + 1
        st.rerun()


def render() -> None:
    """Render the History page."""

    st.title("History")
    st.caption(
        "Analyses recorded in this browser session. Selecting one shows the "
        "stored result; it is not run again."
    )

    raw = st.session_state.get(state_module.ANALYSIS_HISTORY)
    entries = history_module.valid_entries(raw)
    if not entries:
        _render_empty(raw)
        return

    by_id = {entry.entry_id: entry for entry in entries}
    ids = list(by_id)
    remembered = st.session_state.get(state_module.HISTORY_SELECTION)
    index = ids.index(remembered) if remembered in by_id else 0

    # No ``key``: the selection lives in HISTORY_SELECTION, so clearing history
    # can never leave a widget holding an id that no longer exists.
    selected = st.selectbox(
        "Recent analyses",
        options=ids,
        index=index,
        format_func=lambda entry_id: history_module.entry_label(by_id[entry_id]),
        help="Newest first. Entries may come from different datasets.",
    )
    st.session_state[state_module.HISTORY_SELECTION] = selected

    st.divider()
    _render_detail(by_id[selected])
    _render_clear_control(len(entries))


__all__ = ["render"]
