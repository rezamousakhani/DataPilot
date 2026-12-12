"""AI Analyst: ask a question about the active dataset.

The backend owns this entire workflow: the model proposes a plan, the engine
executes it deterministically, and the explanation is validated against the
computed result. This page sends the question and renders exactly what comes
back. It performs no analysis, derives no statistic, and holds no credential —
the provider key lives only in backend configuration.

The form is used deliberately: a text area and a submit button are both form
widgets, so they submit together and the page cannot rebuild mid-question. The
guard after submission plus a rotating nonce prevent a second identical request
on the following rerun.

The last answer is kept in session state, tagged with the dataset it belongs
to, so a rerun (a chart hover, a widget interaction) does not lose the result.
It is only ever shown for the dataset that produced it, and a new submission
clears it before the request starts, so a failed question can never leave the
previous answer looking like its own.
"""

from __future__ import annotations

import streamlit as st

from frontend import history as history_module
from frontend import state as state_module
from frontend.api_client import (
    ASK_QUESTION_MAX_CHARS,
    ApiClient,
    AskAnswer,
    DatasetMetadata,
    DatasetSchema,
)
from frontend.errors import FrontendError, describe_api_error
from frontend.results import render_result


def _render_empty() -> None:
    st.title("AI Analyst")
    st.caption("Ask a question about the active dataset in plain language.")
    st.info(
        "No dataset is active. Upload a CSV or Excel file on the Dataset page "
        "first, then come back and ask a question about it."
    )


def _render_missing_ai(error: FrontendError) -> None:
    """Explain a disabled backend AI configuration in actionable terms."""

    if error.code == "ai_disabled":
        st.warning(
            "The AI analyst is switched off on this backend. It needs "
            "`DATAPILOT_AI_ENABLED=true` and a provider key in the backend "
            "environment. The Dataset and Explorer pages work without it."
        )
        return
    st.error(describe_api_error(error))


def _cached_schema(dataset_id: str) -> DatasetSchema | None:
    """The schema already known for this dataset, if it is still the same one."""

    cached = state_module.cached_schema(dataset_id)
    return cached if isinstance(cached, DatasetSchema) else None


def _load_schema(client: ApiClient, dataset_id: str) -> DatasetSchema | None:
    """Fetch and cache the dataset schema, or degrade to no schema.

    The schema is used only to decide whether a chart is truthful. It is never
    required to display an answer, so a failure here must not fail the answer:
    chart eligibility falls back to the returned values alone.
    """

    cached = _cached_schema(dataset_id)
    if cached is not None:
        return cached
    try:
        schema = client.get_schema(dataset_id)
    except FrontendError:
        return None
    st.session_state[state_module.DATASET_SCHEMA] = schema
    return schema


def _store_answer(dataset_id: str, question: str, answer: AskAnswer) -> None:
    st.session_state[state_module.LAST_ANSWER] = {
        "dataset_id": dataset_id,
        "question": question,
        "answer": answer,
    }


def _stored_answer(dataset_id: str) -> tuple[str | None, AskAnswer] | None:
    """The stored answer for *this* dataset, never another one's."""

    stored = st.session_state.get(state_module.LAST_ANSWER)
    if not isinstance(stored, dict) or stored.get("dataset_id") != dataset_id:
        return None
    answer = stored.get("answer")
    if not isinstance(answer, AskAnswer):
        return None
    question = stored.get("question")
    return (question if isinstance(question, str) else None, answer)


def _record_history(
    dataset_id: str,
    dataset_filename: str,
    question: str,
    answer: AskAnswer,
) -> None:
    """Append one answered analysis, newest first.

    Only an answered envelope is recorded: a refusal or a failure is not an
    analysis result and must never be revisitable as one.
    """

    if not answer.answered:
        return
    existing = history_module.valid_entries(
        st.session_state.get(state_module.ANALYSIS_HISTORY)
    )
    entry = history_module.create_entry(
        dataset_id=dataset_id,
        dataset_filename=dataset_filename,
        question=question,
        answer=answer,
    )
    st.session_state[state_module.ANALYSIS_HISTORY] = history_module.append_entry(
        existing, entry
    )


def render() -> None:
    """Render the AI Analyst page."""

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)
    if not isinstance(metadata, DatasetMetadata) or not isinstance(dataset_id, str):
        _render_empty()
        return

    st.title("AI Analyst")
    st.caption("Ask a question about the active dataset in plain language.")
    st.caption(f"Dataset: {metadata.filename}")

    nonce = st.session_state.get(state_module.ASK_NONCE, 0)
    with st.form(f"{state_module.STATE_PREFIX}ask_form_{nonce}"):
        question = st.text_area(
            "Your question",
            max_chars=ASK_QUESTION_MAX_CHARS,
            placeholder="For example: what is the average amount by region?",
            help=(
                "DataPilot plans the question, computes the answer with the "
                "analysis engine, and explains the verified result."
            ),
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if not submitted:
        stored = _stored_answer(dataset_id)
        if stored is not None:
            stored_question, answer = stored
            render_result(
                answer,
                question=stored_question,
                schema=_cached_schema(dataset_id),
            )
        return
    if not isinstance(question, str) or not question.strip():
        st.warning("Enter a question first.")
        return

    # A new question owns the page: drop the previous answer before the request
    # so a failure cannot leave an older result looking like this one's.
    st.session_state[state_module.LAST_ANSWER] = None
    asked = question.strip()

    try:
        with st.spinner("Analysing your question..."):
            with ApiClient() as client:
                schema = _load_schema(client, dataset_id)
                answer = client.ask_dataset(dataset_id, asked)
    except FrontendError as error:
        _render_missing_ai(error)
        return

    st.session_state[state_module.ASK_NONCE] = int(nonce) + 1
    _store_answer(dataset_id, asked, answer)
    _record_history(dataset_id, metadata.filename, asked, answer)
    render_result(answer, question=asked, schema=schema)
