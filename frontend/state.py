"""Centralized Streamlit session state.

All keys live under one namespace so a reset is explicit and complete. State is
per browser session and in memory only: nothing is written to disk, to the
environment, or to a process-wide cache, and no dataset identifier outlives the
session.
"""

from __future__ import annotations

import copy
from collections.abc import MutableMapping
from typing import Any

STATE_PREFIX = "dp."

DATASET_ID = f"{STATE_PREFIX}dataset_id"
DATASET_METADATA = f"{STATE_PREFIX}dataset_metadata"
DATASET_SCHEMA = f"{STATE_PREFIX}dataset_schema"
DATASET_PREVIEW = f"{STATE_PREFIX}dataset_preview"
ANALYSIS_HISTORY = f"{STATE_PREFIX}analysis_history"
LAST_ANSWER = f"{STATE_PREFIX}last_answer"
CONFIRM_DELETE = f"{STATE_PREFIX}confirm_delete"
#: Rotated after a successful upload so the cleared uploader cannot resubmit
#: the same file on the next run.
UPLOAD_NONCE = f"{STATE_PREFIX}upload_nonce"
#: How many preview rows the Data Explorer asks for. This is a widget key, so it
#: must stay out of ``ACTIVE_DATASET_KEYS`` for the same reason as
#: ``CONFIRM_DELETE``: clearing the active dataset happens after the selectbox
#: exists, and writing a widget key at that point raises.
EXPLORER_LIMIT = f"{STATE_PREFIX}explorer_limit"
#: Rotated after an answered question. Re-keying the form gives a fresh, empty
#: text area, so the same question cannot be resubmitted on rerun. It is a form
#: key, not a defined widget, so writing it is safe at any point — but it stays
#: out of ``ACTIVE_DATASET_KEYS`` to keep the reset rules uniform.
ASK_NONCE = f"{STATE_PREFIX}ask_nonce"
#: Which history entry the History page is showing. Deliberately *not* a widget
#: key: the view derives the selectbox index from it, so a cleared entry can
#: never leave a stale widget value behind.
HISTORY_SELECTION = f"{STATE_PREFIX}history_selection"
#: Rotated after history is cleared, so the confirmation checkbox comes back
#: unchecked instead of remembering the previous confirmation.
HISTORY_CLEAR_NONCE = f"{STATE_PREFIX}history_clear_nonce"

#: Every key this module owns, with the value a new session starts from.
DEFAULTS: dict[str, Any] = {
    DATASET_ID: None,
    DATASET_METADATA: None,
    DATASET_SCHEMA: None,
    DATASET_PREVIEW: None,
    ANALYSIS_HISTORY: [],
    LAST_ANSWER: None,
    CONFIRM_DELETE: False,
    UPLOAD_NONCE: 0,
    # Mirrors ``api_client.PREVIEW_DEFAULT_LIMIT``; a test keeps them equal.
    EXPLORER_LIMIT: 20,
    ASK_NONCE: 0,
    HISTORY_SELECTION: None,
    HISTORY_CLEAR_NONCE: 0,
}

#: The subset that describes the active dataset. Resetting these keeps the
#: user's in-session history but detaches the workspace from a session that may
#: have expired on the backend. ``CONFIRM_DELETE`` is deliberately excluded: it
#: is a widget key, and writing it here would run after the checkbox has been
#: instantiated in the same Streamlit run.
ACTIVE_DATASET_KEYS: tuple[str, ...] = (
    DATASET_ID,
    DATASET_METADATA,
    DATASET_SCHEMA,
    DATASET_PREVIEW,
)


def _target(state: MutableMapping[str, Any] | None) -> MutableMapping[str, Any]:
    """Return the mapping to operate on, defaulting to this session's state."""

    if state is not None:
        return state
    import streamlit as st

    return st.session_state


def initialize_state(state: MutableMapping[str, Any] | None = None) -> None:
    """Create missing keys. Existing values are never overwritten."""

    target = _target(state)
    for key, default in DEFAULTS.items():
        if key not in target:
            target[key] = copy.deepcopy(default)


def reset_state(state: MutableMapping[str, Any] | None = None) -> None:
    """Reset every frontend-owned key, then restore the initial values."""

    target = _target(state)
    for key in DEFAULTS:
        target.pop(key, None)
    initialize_state(target)


def clear_active_dataset(state: MutableMapping[str, Any] | None = None) -> None:
    """Detach the active dataset without touching in-session history."""

    target = _target(state)
    for key in ACTIVE_DATASET_KEYS:
        target[key] = copy.deepcopy(DEFAULTS[key])


def set_active_dataset(
    dataset_id: str,
    metadata: Any,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Record the dataset the workspace is currently working on."""

    target = _target(state)
    target[DATASET_ID] = dataset_id
    target[DATASET_METADATA] = metadata
    target[CONFIRM_DELETE] = False


def cached_schema(
    dataset_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> Any:
    """The schema already fetched for ``dataset_id``, or ``None``.

    A schema fetched for a previous dataset is never returned: the caller would
    otherwise validate one dataset's chart shapes against another's columns.
    """

    cached = _target(state).get(DATASET_SCHEMA)
    if getattr(cached, "dataset_id", None) == dataset_id:
        return cached
    return None
