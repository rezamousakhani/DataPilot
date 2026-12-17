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
#: The preparation plan being built, as a list of operation payloads.
PREPARE_PLAN = f"{STATE_PREFIX}prepare_plan"
#: The last quality report, tagged with the dataset it describes.
PREPARE_QUALITY = f"{STATE_PREFIX}prepare_quality"
#: The last preview, tagged with the dataset and exact plan it was run for.
PREPARE_PREVIEW = f"{STATE_PREFIX}prepare_preview"
#: The current Apply attempt (see ``frontend.prepare.Attempt``).
PREPARE_ATTEMPT = f"{STATE_PREFIX}prepare_attempt"
#: Where the current attempt stands: idle, applying, applied, conflict,
#: uncertain, or failed.
PREPARE_STATUS = f"{STATE_PREFIX}prepare_status"
#: The result of the last successful Apply, kept so a rerun can still show it.
PREPARE_RESULT = f"{STATE_PREFIX}prepare_result"
#: The safe message for the last failed apply, kept across the rerun that
#: renders the attempt's recovery controls.
PREPARE_ERROR = f"{STATE_PREFIX}prepare_error"
#: The latest AI preparation proposal for the active dataset (never auto-applied).
PREPARE_AI_PROPOSAL = f"{STATE_PREFIX}prepare_ai_proposal"
#: The safe message from the last AI preparation proposal failure/refusal.
PREPARE_AI_ERROR = f"{STATE_PREFIX}prepare_ai_error"
#: Which existing operation is open in the edit form, or None.
PREPARE_EDIT_INDEX = f"{STATE_PREFIX}prepare_edit_index"
#: The version chain fetched for the active dataset, tagged with its id.
PREPARE_VERSIONS = f"{STATE_PREFIX}prepare_versions"
#: The version selected in the history selector. A widget key, so it stays out
#: of ``ACTIVE_DATASET_KEYS``; the view clears it before rendering when the
#: stored identifier is no longer one of the options.
PREPARE_VERSION_CHOICE = f"{STATE_PREFIX}prepare_version_choice"
#: How many rows the preparation preview asks for. A widget key, so it stays
#: out of ``ACTIVE_DATASET_KEYS`` for the same reason as ``EXPLORER_LIMIT``.
PREPARE_LIMIT = f"{STATE_PREFIX}prepare_limit"
#: The sample dataset the active dataset came from, tagged with its dataset id.
#: A derived version gets a new id; sample guidance is re-resolved for it before
#: this tag is set to the new id.
ACTIVE_SAMPLE = f"{STATE_PREFIX}active_sample"
#: Verified sample lineage by dataset id. Unlike ACTIVE_SAMPLE, this survives
#: dataset switches so derived versions and original samples can be re-tagged
#: without guessing identity from a user-controlled filename.
SAMPLE_LINEAGE = f"{STATE_PREFIX}sample_lineage"
#: Which curated questions remain valid for the active dataset, with any UI
#: notice. Also tagged with the dataset id so stale guidance is never shown.
SAMPLE_GUIDANCE = f"{STATE_PREFIX}sample_guidance"
#: One-shot question text chosen from the example list. Consumed at the start
#: of the next Analyst render to prefill the form, then cleared.
ASK_DRAFT = f"{STATE_PREFIX}ask_draft"
#: The last deterministic demo run, tagged with the dataset it belongs to.
DEMO_RESULT = f"{STATE_PREFIX}demo_result"
#: The conversation context view for the active dataset, tagged with its id.
CONVERSATION = f"{STATE_PREFIX}conversation"
#: The last deterministic insights response, tagged with its dataset id.
INSIGHTS = f"{STATE_PREFIX}insights"
#: The last optional AI narrative over insights, tagged with its dataset id.
INSIGHT_NARRATIVE = f"{STATE_PREFIX}insight_narrative"
#: The last generic deterministic Plan Builder run for this dataset.
PLAN_BUILDER_RESULT = f"{STATE_PREFIX}plan_builder_result"
#: The last prepared dataset download, tagged with its dataset and format.
DATASET_EXPORT = f"{STATE_PREFIX}dataset_export"
#: The last generated PDF report, tagged with its dataset id.
REPORT = f"{STATE_PREFIX}report"
#: Which snapshot format the Dataset page offers. A widget key, so it stays
#: out of ``ACTIVE_DATASET_KEYS`` like the other widget keys above.
EXPORT_FORMAT = f"{STATE_PREFIX}export_format"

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
    PREPARE_PLAN: [],
    PREPARE_QUALITY: None,
    PREPARE_PREVIEW: None,
    PREPARE_ATTEMPT: None,
    PREPARE_STATUS: "idle",
    PREPARE_RESULT: None,
    PREPARE_ERROR: None,
    PREPARE_AI_PROPOSAL: None,
    PREPARE_AI_ERROR: None,
    PREPARE_EDIT_INDEX: None,
    PREPARE_VERSIONS: None,
    PREPARE_VERSION_CHOICE: None,
    # Mirrors ``api_client.PREVIEW_DEFAULT_LIMIT``; a test keeps them equal.
    PREPARE_LIMIT: 20,
    ACTIVE_SAMPLE: None,
    SAMPLE_LINEAGE: {},
    SAMPLE_GUIDANCE: None,
    ASK_DRAFT: None,
    DEMO_RESULT: None,
    CONVERSATION: None,
    INSIGHTS: None,
    INSIGHT_NARRATIVE: None,
    PLAN_BUILDER_RESULT: None,
    DATASET_EXPORT: None,
    REPORT: None,
    EXPORT_FORMAT: "csv",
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
    # A plan, its preview, and its Apply attempt all belong to one dataset, so
    # detaching the dataset detaches them too. ``PREPARE_LIMIT`` is a widget key
    # and is deliberately excluded, like ``CONFIRM_DELETE`` above.
    PREPARE_PLAN,
    PREPARE_QUALITY,
    PREPARE_PREVIEW,
    PREPARE_ATTEMPT,
    PREPARE_STATUS,
    PREPARE_RESULT,
    PREPARE_ERROR,
    PREPARE_AI_PROPOSAL,
    PREPARE_AI_ERROR,
    PREPARE_EDIT_INDEX,
    PREPARE_VERSIONS,
    ACTIVE_SAMPLE,
    SAMPLE_GUIDANCE,
    ASK_DRAFT,
    DEMO_RESULT,
    CONVERSATION,
    INSIGHTS,
    INSIGHT_NARRATIVE,
    PLAN_BUILDER_RESULT,
    DATASET_EXPORT,
    REPORT,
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
    """Record the dataset the workspace is currently working on.

    Switching to a *different* dataset resets every dataset-scoped key — the
    cached schema, the preview, and the preparation plan, preview, attempt,
    status, and result — so nothing produced for the previous dataset can be
    shown against the new one. Setting the same dataset active again is
    idempotent: an in-progress preparation survives a same-dataset transition.
    """

    target = _target(state)
    if target.get(DATASET_ID) != dataset_id:
        for key in ACTIVE_DATASET_KEYS:
            if key in (DATASET_ID, DATASET_METADATA):
                continue
            target[key] = copy.deepcopy(DEFAULTS[key])
    target[DATASET_ID] = dataset_id
    target[DATASET_METADATA] = metadata
    target[CONFIRM_DELETE] = False


def set_active_sample(
    sample_id: str,
    dataset_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Tag the active dataset as a copy of one curated sample.

    The tag is keyed by dataset id so it can never describe another dataset:
    a derived version has its own id and therefore loses the tag.
    """

    _target(state)[ACTIVE_SAMPLE] = {
        "dataset_id": dataset_id,
        "sample_id": sample_id,
    }


def active_sample_id(
    dataset_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> str | None:
    """Return the sample id for ``dataset_id``, or ``None`` when it is not one."""

    record = _target(state).get(ACTIVE_SAMPLE)
    if not isinstance(record, dict) or record.get("dataset_id") != dataset_id:
        return None
    sample_id = record.get("sample_id")
    return sample_id if isinstance(sample_id, str) else None


def clear_active_sample(state: MutableMapping[str, Any] | None = None) -> None:
    """Remove the active-sample tag without touching verified lineage."""

    _target(state)[ACTIVE_SAMPLE] = None


def set_sample_lineage(
    dataset_id: str,
    sample_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Record a verified sample identity for one dataset id."""

    target = _target(state)
    record = target.get(SAMPLE_LINEAGE)
    if not isinstance(record, dict):
        record = {}
        target[SAMPLE_LINEAGE] = record
    record[dataset_id] = sample_id


def sample_id_for_lineage(
    dataset_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> str | None:
    """Return a verified sample identity for ``dataset_id``, if one exists."""

    record = _target(state).get(SAMPLE_LINEAGE)
    if not isinstance(record, dict):
        return None
    sample_id = record.get(dataset_id)
    return sample_id if isinstance(sample_id, str) else None


def clear_sample_lineage(
    dataset_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> None:
    """Forget one dataset's verified sample identity."""

    record = _target(state).get(SAMPLE_LINEAGE)
    if isinstance(record, dict):
        record.pop(dataset_id, None)


def set_sample_guidance(guidance: Any, state: MutableMapping[str, Any] | None = None) -> None:
    """Store the resolved sample guidance for the active dataset."""

    _target(state)[SAMPLE_GUIDANCE] = guidance


def sample_guidance(
    dataset_id: str,
    state: MutableMapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Return resolved guidance only when it belongs to ``dataset_id``."""

    record = _target(state).get(SAMPLE_GUIDANCE)
    if isinstance(record, dict) and record.get("dataset_id") == dataset_id:
        return record
    return None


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
