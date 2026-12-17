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
from typing import Any

import streamlit as st

from frontend import history as history_module
from frontend import navigation
from frontend import plan_builder as plan_builder_module
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import (
    ASK_QUESTION_MAX_CHARS,
    ApiClient,
    AskAnswer,
    ConversationTurn,
    ConversationView,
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


def _stored_conversation(dataset_id: str) -> tuple[ConversationTurn, ...]:
    """The last fetched conversation view, only when it matches this dataset."""

    record = st.session_state.get(state_module.CONVERSATION)
    if not isinstance(record, dict) or record.get("dataset_id") != dataset_id:
        return ()
    turns = record.get("turns")
    if not isinstance(turns, (list, tuple)):
        return ()
    if any(not isinstance(turn, ConversationTurn) for turn in turns):
        return ()
    return tuple(turns)


def _load_conversation(
    client: ApiClient,
    dataset_id: str,
) -> tuple[ConversationTurn, ...]:
    """Fetch the backend's bounded context for this dataset, degrading safely."""

    getter = getattr(client, "get_conversation", None)
    if not callable(getter):
        return _stored_conversation(dataset_id)
    try:
        view = getter(dataset_id)
    except FrontendError:
        return _stored_conversation(dataset_id)
    if not isinstance(view, ConversationView) or view.dataset_id != dataset_id:
        return ()
    st.session_state[state_module.CONVERSATION] = {
        "dataset_id": dataset_id,
        "turns": view.turns,
    }
    return view.turns


def _render_conversation(
    client: ApiClient,
    dataset_id: str,
    turns: tuple[ConversationTurn, ...],
) -> None:
    """Show the active dataset's prior questions and a safe clear action."""

    if not turns:
        return
    with st.expander(f"Conversation context ({len(turns)} prior turn(s))"):
        st.caption(
            "Follow-up questions on this dataset can refer to these earlier "
            "turns. Context expires automatically and is never shared with "
            "another dataset."
        )
        for index, turn in enumerate(turns, start=1):
            st.caption(f"{index}. {turn.question}")
    if st.button(
        "Clear conversation",
        key=f"{state_module.STATE_PREFIX}clear_conversation",
    ):
        clearer = getattr(client, "clear_conversation", None)
        try:
            if callable(clearer):
                clearer(dataset_id)
        except FrontendError as error:
            st.error(describe_api_error(error))
            return
        st.session_state[state_module.CONVERSATION] = None
        st.session_state[state_module.LAST_ANSWER] = None
        st.rerun()


def _sample_for(dataset_id: str) -> samples_module.SampleDataset | None:
    """The curated sample this dataset was loaded from, if it still is one."""

    return samples_module.get_sample(
        state_module.active_sample_id(dataset_id)
    )


def _render_guidance_notice(dataset_id: str) -> None:
    guidance = state_module.sample_guidance(dataset_id)
    if guidance is not None:
        notice = guidance.get("notice")
        if isinstance(notice, str) and notice:
            st.info(notice)


def _validated_guidance(
    sample: samples_module.SampleDataset,
    dataset_id: str,
) -> tuple[tuple[samples_module.SampleQuestion, ...], str | None]:
    """Return only explicitly validated questions, or a fail-closed notice."""

    guidance = state_module.sample_guidance(dataset_id)
    if guidance is None:
        return (), "Guided questions could not be verified for this dataset."
    if guidance.get("sample_id") != sample.sample_id:
        return (), "The recorded guided questions do not belong to this dataset."

    total = guidance.get("total_questions")
    if (
        not isinstance(total, int)
        or isinstance(total, bool)
        or total != len(sample.questions)
    ):
        return (), "The recorded guided questions could not be read."

    texts = guidance.get("question_texts")
    if not isinstance(texts, (list, tuple)) or any(
        not isinstance(text, str) for text in texts
    ):
        return (), "The recorded guided questions could not be read."
    if len(texts) > total or len(set(texts)) != len(texts):
        return (), "The recorded guided questions could not be read."

    by_text = {question.text: question for question in sample.questions}
    if any(text not in by_text for text in texts):
        return (), "The recorded guided questions are invalid for this sample."
    return tuple(by_text[text] for text in texts), None


def _guided_questions(
    sample: samples_module.SampleDataset,
    dataset_id: str,
) -> tuple[samples_module.SampleQuestion, ...]:
    """Questions explicitly validated for this dataset; never a fallback."""

    questions, _notice = _validated_guidance(sample, dataset_id)
    return questions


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
    client: ApiClient,
) -> None:
    """Execute one guided question through the deterministic analysis endpoint."""

    plan = item.plan_payload()
    # A new run owns the page: drop earlier answers before the request.
    st.session_state[state_module.LAST_ANSWER] = None
    st.session_state[state_module.PLAN_BUILDER_RESULT] = None
    try:
        with st.spinner("Running the deterministic analysis..."):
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
    client: ApiClient,
) -> None:
    """Guided questions for the active sample, with a deterministic demo path."""

    if sample is None:
        return

    questions, notice = _validated_guidance(sample, dataset_id)
    if not questions:
        st.info(notice or "No guided questions are available for this dataset.")
        return

    st.divider()
    st.subheader("Example questions")
    st.caption(
        f"From the {sample.title} sample. Selecting a question fills the "
        "question box above. Every question also runs as a deterministic demo "
        "through the backend analysis engine — no AI key required."
    )

    texts = [item.text for item in questions]
    select_key = f"{state_module.STATE_PREFIX}sample_question_{sample.sample_id}"
    selected = st.selectbox(
        "Guided question",
        options=texts,
        key=select_key,
        on_change=_queue_selected_question,
        args=(select_key,),
    )
    item = questions[texts.index(selected)]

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
        _run_demo(dataset_id, item, metadata, client)


_PLAN_BUILDER_FORM_KEY = f"{state_module.STATE_PREFIX}plan_builder_form"
_PLAN_BUILDER_RUN_KEY = f"{state_module.STATE_PREFIX}plan_builder_run"


def _store_plan_builder_result(
    dataset_id: str,
    plan: dict[str, Any],
    result: DeterministicAnalysis,
) -> None:
    st.session_state[state_module.PLAN_BUILDER_RESULT] = {
        "dataset_id": dataset_id,
        "plan": plan,
        "result": result,
    }


def _render_plan_builder_result(
    dataset_id: str,
    schema: DatasetSchema,
    metadata: DatasetMetadata,
) -> None:
    stored = st.session_state.get(state_module.PLAN_BUILDER_RESULT)
    if not isinstance(stored, dict) or stored.get("dataset_id") != dataset_id:
        return
    result = stored.get("result")
    plan = stored.get("plan")
    if not isinstance(result, DeterministicAnalysis) or not isinstance(plan, dict):
        return
    st.caption("Last deterministic Plan Builder run")
    render_deterministic_result(
        result,
        question=f"Deterministic plan: {plan.get('operation', 'analysis')}",
        plan=plan,
        schema=schema,
        dataset_filename=metadata.filename,
    )


def _render_plan_builder(
    dataset_id: str,
    metadata: DatasetMetadata,
    client: ApiClient,
) -> None:
    """Build and run a simple deterministic plan without AI."""

    st.divider()
    st.subheader("Deterministic Plan Builder")
    st.caption(
        "Build a simple analysis plan from the active dataset's columns. The "
        "backend validates and executes it; no AI provider or key is needed."
    )
    schema = _load_schema(client, dataset_id)
    if schema is None or not schema.columns:
        st.info("The Plan Builder needs the dataset schema, which is unavailable.")
        return

    names = tuple(column.name for column in schema.columns)
    with st.form(_PLAN_BUILDER_FORM_KEY):
        operation = st.selectbox(
            "Operation",
            options=plan_builder_module.OPERATIONS,
            key=f"{state_module.STATE_PREFIX}plan_builder_operation",
        )
        column: str | None = None
        group_column: str | None = None
        date_column: str | None = None
        date_granularity: str | None = None
        aggregation: str | None = None
        aggregation_column: str | None = None
        limit = 10

        if operation in plan_builder_module.COLUMN_REQUIRED_OPERATIONS:
            if operation in plan_builder_module.ORDERED_AGGREGATES:
                options = tuple(
                    name
                    for name in names
                    if schema.kinds.get(name) in {"numeric", "datetime"}
                )
            elif operation in plan_builder_module.NUMERIC_AGGREGATES:
                options = tuple(
                    name for name in names if schema.kinds.get(name) == "numeric"
                )
            else:
                options = names
            column = st.selectbox(
                "Column",
                options=options,
                key=f"{state_module.STATE_PREFIX}plan_builder_column",
            )
        elif operation == "missing_values":
            choice = st.selectbox(
                "Column",
                options=("", *names),
                format_func=lambda value: "All columns" if value == "" else value,
                key=f"{state_module.STATE_PREFIX}plan_builder_missing_column",
            )
            column = choice or None

        if operation in plan_builder_module.GROUPED_OPERATIONS:
            date_options = plan_builder_module.date_columns(schema)
            if date_options:
                group_mode = st.selectbox(
                    "Group by",
                    options=("Column", "Date bucket"),
                    key=f"{state_module.STATE_PREFIX}plan_builder_group_mode",
                )
            else:
                group_mode = "Column"
            if group_mode == "Column":
                group_column = st.selectbox(
                    "Group column",
                    options=names,
                    key=f"{state_module.STATE_PREFIX}plan_builder_group_column",
                )
            else:
                date_column = st.selectbox(
                    "Date column",
                    options=date_options,
                    key=f"{state_module.STATE_PREFIX}plan_builder_date_column",
                )
                date_granularity = st.selectbox(
                    "Granularity",
                    options=plan_builder_module.DATE_GRANULARITIES,
                    key=f"{state_module.STATE_PREFIX}plan_builder_granularity",
                )
            aggregation = st.selectbox(
                "Aggregation",
                options=plan_builder_module.AGGREGATION_FUNCTIONS,
                key=f"{state_module.STATE_PREFIX}plan_builder_aggregation",
            )
            options = plan_builder_module.columns_for_aggregation(schema, aggregation)
            if options:
                aggregation_column = st.selectbox(
                    "Aggregation column",
                    options=options,
                    key=f"{state_module.STATE_PREFIX}plan_builder_aggregation_column",
                )
            elif aggregation != "count":
                st.info("No column in this dataset supports this aggregation.")
            limit = st.selectbox(
                "Result rows",
                options=(10, 25, 50, 100),
                key=f"{state_module.STATE_PREFIX}plan_builder_limit",
            )

        filter_column: str | None = None
        filter_operator: str | None = None
        filter_value: Any = None
        if st.checkbox(
            "Add a filter",
            key=f"{state_module.STATE_PREFIX}plan_builder_filter_checkbox",
        ):
            filter_column = st.selectbox(
                "Filter column",
                options=names,
                key=f"{state_module.STATE_PREFIX}plan_builder_filter_column",
            )
            filter_kind = schema.kinds.get(filter_column, "")
            filter_operator = st.selectbox(
                "Comparison",
                options=plan_builder_module.FILTER_OPERATORS.get(filter_kind, ()),
                key=f"{state_module.STATE_PREFIX}plan_builder_filter_operator",
            )
            if filter_operator not in plan_builder_module.NULL_OPERATORS:
                if filter_kind == "numeric":
                    filter_value = st.number_input(
                        "Filter value",
                        value=0.0,
                        key=f"{state_module.STATE_PREFIX}plan_builder_filter_number",
                    )
                elif filter_kind == "boolean":
                    filter_value = st.selectbox(
                        "Filter value",
                        options=(True, False),
                        key=f"{state_module.STATE_PREFIX}plan_builder_filter_bool",
                    )
                else:
                    filter_value = st.text_input(
                        "Filter value",
                        key=f"{state_module.STATE_PREFIX}plan_builder_filter_text",
                    )

        submitted = st.form_submit_button(
            "Run deterministic plan",
            type="primary",
            key=_PLAN_BUILDER_RUN_KEY,
        )

    if submitted:
        # A new submission owns the page: drop the previous result before any
        # local or backend failure can leave it looking current.
        st.session_state[state_module.PLAN_BUILDER_RESULT] = None
        try:
            plan = plan_builder_module.build_plan(
                schema,
                operation=operation,
                column=column,
                group_column=group_column,
                date_column=date_column,
                date_granularity=date_granularity,
                aggregation=aggregation,
                aggregation_column=aggregation_column,
                limit=limit,
                filter_column=filter_column,
                filter_operator=filter_operator,
                filter_value=filter_value,
            )
        except plan_builder_module.PlanBuilderError as error:
            st.error(str(error))
        else:
            try:
                with st.spinner("Running the deterministic plan..."):
                    result = client.run_analysis(dataset_id, plan)
            except FrontendError as error:
                st.error(describe_api_error(error))
            else:
                _store_plan_builder_result(dataset_id, plan, result)
                st.rerun()

    _render_plan_builder_result(dataset_id, schema, metadata)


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

    with ApiClient() as client:
        sample = _sample_for(dataset_id)
        prefill = _consume_draft()
        nonce = int(st.session_state.get(state_module.ASK_NONCE, 0))

        st.title("AI Analyst")
        st.caption("Ask a question about the active dataset in plain language.")
        st.caption(f"Dataset: {metadata.filename}")
        _render_guidance_notice(dataset_id)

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
            conversation = _load_conversation(client, dataset_id)
            _render_conversation(client, dataset_id, conversation)
            _render_stored_result(dataset_id, metadata)
            _render_examples(dataset_id, sample, metadata, client)
            _render_plan_builder(dataset_id, metadata, client)
            return
        if not isinstance(question, str) or not question.strip():
            st.warning("Enter a question first.")
            conversation = _load_conversation(client, dataset_id)
            _render_conversation(client, dataset_id, conversation)
            _render_examples(dataset_id, sample, metadata, client)
            _render_plan_builder(dataset_id, metadata, client)
            return

        # A new question owns the page: drop the previous answer and demo before
        # the request so a failure cannot leave an older result looking like this
        # one's.
        st.session_state[state_module.LAST_ANSWER] = None
        st.session_state[state_module.DEMO_RESULT] = None
        st.session_state[state_module.PLAN_BUILDER_RESULT] = None
        asked = question.strip()

        try:
            with st.spinner("Analysing your question..."):
                schema = _load_schema(client, dataset_id)
                answer = client.ask_dataset(dataset_id, asked)
        except FrontendError as error:
            _render_missing_ai(error, has_sample=sample is not None)
            _render_examples(dataset_id, sample, metadata, client)
            _render_plan_builder(dataset_id, metadata, client)
            return

        st.session_state[state_module.ASK_NONCE] = int(nonce) + 1
        _store_answer(dataset_id, asked, answer)
        _record_history(dataset_id, metadata.filename, asked, answer)
        # Keep the displayed conversation in sync for the next rerun; the
        # backend remains the authoritative store for follow-up context.
        _load_conversation(client, dataset_id)
        render_result(
            answer,
            question=asked,
            schema=schema,
            dataset_filename=metadata.filename,
        )
        _render_examples(dataset_id, sample, metadata, client)
        _render_plan_builder(dataset_id, metadata, client)
