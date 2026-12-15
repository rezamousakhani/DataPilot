"""AI Analyst: ask a question, or run a guided deterministic demo.

The backend owns the entire AI workflow: the model proposes a plan, the engine
executes it deterministically, and the explanation is validated against the
computed result. This page sends the question and renders exactly what comes
back. It performs no analysis, derives no statistic, and holds no credential —
the provider key lives only in backend configuration.

When the active dataset is one of the curated samples, the page also offers
its guided questions. Each question carries a fixed, validated analysis plan
that runs through ``POST /datasets/{id}/analysis`` — the same deterministic
endpoint the AI pipeline executes against, reached without a model. Those
results are labelled "Deterministic Demo" and are never presented as AI output.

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

from collections.abc import Mapping

import streamlit as st

from frontend import history as history_module
from frontend import navigation
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import (
    ASK_QUESTION_MAX_CHARS,
    ApiClient,
    AskAnswer,
    DatasetMetadata,
    DatasetSchema,
    DeterministicAnalysis,
)
from frontend.errors import FrontendError, describe_api_error
from frontend.results import render_deterministic_result, render_result


def _render_empty() -> None:
    st.title("AI Analyst")
    st.caption("Ask a question about the active dataset in plain language.")
    st.info(
        "No dataset is active. Load a sample dataset or upload a CSV or Excel "
        "file on the Dataset page first, then come back and ask a question "
        "about it."
    )
    navigation.page_link("dataset", label="Go to the Dataset page", icon="📁")


def _render_missing_ai(error: FrontendError, *, has_sample: bool = False) -> None:
    """Explain a disabled backend AI configuration in actionable terms."""

    if error.code == "ai_disabled":
        st.warning(
            "The AI analyst is switched off on this backend. It needs "
            "`DATAPILOT_AI_ENABLED=true` and a provider key in the backend "
            "environment. The Dataset and Explorer pages work without it."
        )
        if has_sample:
            st.caption(
                "The example questions below still run as deterministic "
                "demos without an AI key."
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


def _sample_for(dataset_id: str) -> samples_module.SampleDataset | None:
    """The curated sample this dataset was loaded from, if it still is one."""

    return samples_module.get_sample(
        state_module.active_sample_id(dataset_id)
    )


def _store_demo(
    dataset_id: str,
    question: str,
    plan: dict[str, object],
    *,
    result: DeterministicAnalysis | None = None,
    error: str | None = None,
) -> None:
    st.session_state[state_module.DEMO_RESULT] = {
        "dataset_id": dataset_id,
        "question": question,
        "plan": plan,
        "result": result,
        "error": error,
    }


def _stored_demo(dataset_id: str) -> dict[str, object] | None:
    stored = st.session_state.get(state_module.DEMO_RESULT)
    if not isinstance(stored, dict) or stored.get("dataset_id") != dataset_id:
        return None
    return stored


def _run_demo(
    dataset_id: str,
    item: samples_module.SampleQuestion,
    metadata: DatasetMetadata,
) -> None:
    """Execute one guided question through the deterministic analysis endpoint."""

    plan = item.plan_payload()
    # A new run owns the page: drop the previous AI answer before the request.
    st.session_state[state_module.LAST_ANSWER] = None
    try:
        with st.spinner("Running the deterministic analysis..."):
            with ApiClient() as client:
                _load_schema(client, dataset_id)
                result = client.run_analysis(dataset_id, plan)
    except FrontendError as error:
        _store_demo(
            dataset_id,
            item.text,
            plan,
            error=describe_api_error(error),
        )
        st.rerun()
        return
    _store_demo(dataset_id, item.text, plan, result=result)
    st.rerun()


def _render_stored_result(dataset_id: str, metadata: DatasetMetadata) -> None:
    stored_answer = _stored_answer(dataset_id)
    if stored_answer is not None:
        stored_question, answer = stored_answer
        render_result(
            answer,
            question=stored_question,
            schema=_cached_schema(dataset_id),
            dataset_filename=metadata.filename,
        )
        return

    demo = _stored_demo(dataset_id)
    if demo is None:
        return
    error = demo.get("error")
    if isinstance(error, str) and error:
        st.error(error)
        return
    result = demo.get("result")
    if not isinstance(result, DeterministicAnalysis):
        return
    question = demo.get("question")
    plan = demo.get("plan")
    render_deterministic_result(
        result,
        question=question if isinstance(question, str) else None,
        plan=plan if isinstance(plan, Mapping) else None,
        schema=_cached_schema(dataset_id),
        dataset_filename=metadata.filename,
    )


def _queue_selected_question(select_key: str) -> None:
    """Selectbox callback: hand the chosen question to the next render."""

    selected = st.session_state.get(select_key)
    if isinstance(selected, str) and selected:
        st.session_state[state_module.ASK_DRAFT] = selected


def _render_examples(
    dataset_id: str,
    sample: samples_module.SampleDataset | None,
    metadata: DatasetMetadata,
) -> None:
    """Guided questions for the active sample, with a deterministic demo path."""

    if sample is None:
        return

    st.divider()
    st.subheader("Example questions")
    st.caption(
        f"From the {sample.title} sample. Selecting a question fills the "
        "question box above. Every question also runs as a deterministic demo "
        "through the backend analysis engine — no AI key required."
    )

    texts = [item.text for item in sample.questions]
    select_key = f"{state_module.STATE_PREFIX}sample_question_{sample.sample_id}"
    selected = st.selectbox(
        "Guided question",
        options=texts,
        key=select_key,
        on_change=_queue_selected_question,
        args=(select_key,),
    )
    item = sample.questions[texts.index(selected)]

    use_col, demo_col = st.columns(2)
    if use_col.button(
        "Use selected question",
        key=f"{state_module.STATE_PREFIX}use_question_{sample.sample_id}",
    ):
        st.session_state[state_module.ASK_DRAFT] = item.text
        st.rerun()
    if demo_col.button(
        "Run deterministic demo",
        type="primary",
        key=f"{state_module.STATE_PREFIX}run_demo_{sample.sample_id}",
    ):
        _run_demo(dataset_id, item, metadata)


def _consume_draft() -> str:
    """Apply a queued example question, returning the form's initial text.

    Rotating the form nonce gives the text area a fresh identity, so the
    prefilled value is used for exactly this render and the previous result
    is cleared before a new question starts.
    """

    pending = st.session_state.pop(state_module.ASK_DRAFT, None)
    if not isinstance(pending, str) or not pending.strip():
        return ""
    text = pending.strip()
    st.session_state[state_module.ASK_NONCE] = (
        int(st.session_state.get(state_module.ASK_NONCE, 0)) + 1
    )
    st.session_state[state_module.LAST_ANSWER] = None
    st.session_state[state_module.DEMO_RESULT] = None
    return text


def render() -> None:
    """Render the AI Analyst page."""

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)
    if not isinstance(metadata, DatasetMetadata) or not isinstance(dataset_id, str):
        _render_empty()
        return

    sample = _sample_for(dataset_id)
    prefill = _consume_draft()
    nonce = int(st.session_state.get(state_module.ASK_NONCE, 0))

    st.title("AI Analyst")
    st.caption("Ask a question about the active dataset in plain language.")
    st.caption(f"Dataset: {metadata.filename}")

    with st.form(f"{state_module.STATE_PREFIX}ask_form_{nonce}"):
        question = st.text_area(
            "Your question",
            value=prefill,
            max_chars=ASK_QUESTION_MAX_CHARS,
            placeholder="For example: what is the average amount by region?",
            help=(
                "DataPilot plans the question, computes the answer with the "
                "analysis engine, and explains the verified result."
            ),
            key=f"{state_module.STATE_PREFIX}ask_question_{nonce}",
        )
        submitted = st.form_submit_button("Ask", type="primary")

    if not submitted:
        _render_stored_result(dataset_id, metadata)
        _render_examples(dataset_id, sample, metadata)
        return
    if not isinstance(question, str) or not question.strip():
        st.warning("Enter a question first.")
        _render_examples(dataset_id, sample, metadata)
        return

    # A new question owns the page: drop the previous answer and demo before
    # the request so a failure cannot leave an older result looking like this
    # one's.
    st.session_state[state_module.LAST_ANSWER] = None
    st.session_state[state_module.DEMO_RESULT] = None
    asked = question.strip()

    try:
        with st.spinner("Analysing your question..."):
            with ApiClient() as client:
                schema = _load_schema(client, dataset_id)
                answer = client.ask_dataset(dataset_id, asked)
    except FrontendError as error:
        _render_missing_ai(error, has_sample=sample is not None)
        _render_examples(dataset_id, sample, metadata)
        return

    st.session_state[state_module.ASK_NONCE] = int(nonce) + 1
    _store_answer(dataset_id, asked, answer)
    _record_history(dataset_id, metadata.filename, asked, answer)
    render_result(
        answer,
        question=asked,
        schema=schema,
        dataset_filename=metadata.filename,
    )
    _render_examples(dataset_id, sample, metadata)
