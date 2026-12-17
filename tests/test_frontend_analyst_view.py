"""AI Analyst view: submission, rendering, and failure surfaces.

Driven through Streamlit's real ``AppTest`` so the form, the submit button, and
the guard are exercised exactly as a user would, with the API client replaced by
a stand-in that records the calls the view made.
"""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import (
    AnalysisExecution,
    AskAnalysis,
    AskAnswer,
    AskExplanation,
    AskFilter,
    ConversationTurn,
    ConversationView,
    DatasetColumn,
    DatasetColumnSchema,
    DatasetMetadata,
    DatasetSchema,
    DeterministicAnalysis,
)
from frontend.errors import ErrorKind, FrontendError
from frontend.views import analyst

DATASET_ID = "a" * 32

SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import analyst\n"
    "analyst.render()\n"
)


def _metadata() -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=DATASET_ID,
        filename="sales.csv",
        file_type="csv",
        row_count=2,
        column_count=2,
        columns=(
            DatasetColumn(name="region", data_type="object"),
            DatasetColumn(name="amount", data_type="float64"),
        ),
        created_at="2026-12-11T17:00:00+00:00",
        expires_at="2026-12-11T18:00:00+00:00",
    )


def _answered(
    *,
    text: str = "The dataset contains 2 rows.",
    source: str = "ai_assisted",
    rows: tuple[dict[str, Any], ...] = ({"row_count": 2},),
    truncated: bool = False,
    filters: tuple[AskFilter, ...] = (),
    evidence: tuple[str, ...] = ("The stored snapshot contains 2 rows.",),
) -> AskAnswer:
    return AskAnswer(
        status="answered",
        analysis=AskAnalysis(
            operation="count_rows",
            columns_used=(),
            group_by=(),
            filters_applied=filters,
            source_row_count=2,
            matched_row_count=2,
            result_row_count=len(rows),
            rows=rows,
            truncated=truncated,
            row_limit=100,
            evidence=evidence,
            limitations=("Results describe the stored snapshot.",),
        ),
        explanation=AskExplanation(text=text, source=source, verified=True),
    )


def _deterministic() -> DeterministicAnalysis:
    return DeterministicAnalysis(
        dataset_id=DATASET_ID,
        analysis=_answered().analysis,
        execution=AnalysisExecution(
            engine="duckdb",
            duration_ms=1.0,
            sql='SELECT COUNT(*) AS "row_count" FROM dataset',
            parameter_count=0,
            row_limit=100,
            truncated=False,
        ),
    )


class _FakeClient:
    def __init__(
        self,
        *,
        answer: AskAnswer | None = None,
        error: FrontendError | None = None,
        schema_error: FrontendError | None = None,
        analysis_error: FrontendError | None = None,
        conversation_error: FrontendError | None = None,
    ) -> None:
        self._answer = answer or _answered()
        self._error = error
        self._schema_error = schema_error
        self._analysis_error = analysis_error
        self._conversation_error = conversation_error
        self.questions: list[tuple[str, str]] = []
        self.schema_calls: list[str] = []
        self.analysis_plans: list[tuple[str, dict[str, Any]]] = []
        self.analysis_result = _deterministic()
        self.turns: dict[str, tuple[ConversationTurn, ...]] = {}
        self.conversation_calls: list[str] = []
        self.cleared: list[str] = []
        self.closed = 0

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed += 1

    def ask_dataset(self, dataset_id: str, question: str) -> AskAnswer:
        self.questions.append((dataset_id, question))
        if self._error is not None:
            raise self._error
        return self._answer

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        self.schema_calls.append(dataset_id)
        if self._schema_error is not None:
            raise self._schema_error
        return DatasetSchema(
            dataset_id=dataset_id,
            row_count=2,
            columns=(
                DatasetColumnSchema(name="region", kind="string"),
                DatasetColumnSchema(name="amount", kind="numeric"),
            ),
        )

    def run_analysis(self, dataset_id: str, plan: dict[str, Any]) -> DeterministicAnalysis:
        self.analysis_plans.append((dataset_id, plan))
        if self._analysis_error is not None:
            raise self._analysis_error
        return self.analysis_result

    def get_conversation(self, dataset_id: str) -> ConversationView:
        self.conversation_calls.append(dataset_id)
        if self._conversation_error is not None:
            raise self._conversation_error
        return ConversationView(
            dataset_id=dataset_id,
            turns=self.turns.get(dataset_id, ()),
        )

    def clear_conversation(self, dataset_id: str) -> None:
        self.cleared.append(dataset_id)
        self.turns.pop(dataset_id, None)


def _render(client: _FakeClient, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)
    return AppTest.from_string(SCRIPT).run()


def _with_dataset(app: AppTest) -> AppTest:
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    return app


def _ask(app: AppTest, question: str) -> AppTest:
    app.text_area[0].set_value(question)
    app.button[0].click()
    return app.run()


# ---------------------------------------------------------------------------
# Successful submission
# ---------------------------------------------------------------------------


def test_renders_the_form_without_a_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    assert list(app.exception) == []
    assert app.title[0].value == "AI Analyst"
    assert any("No dataset is active" in info.value for info in app.info)
    # No form is offered at all without a dataset.
    assert len(app.text_area) == 0
    assert client.questions == []


def test_missing_dataset_id_with_metadata_still_shows_the_empty_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    app.run()

    assert any("No dataset is active" in info.value for info in app.info)
    assert client.questions == []


def test_question_is_submitted_with_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    assert app.title[0].value == "AI Analyst"
    assert len(app.text_area) == 1

    _ask(app, "how many rows?")

    assert list(app.exception) == []
    assert client.questions == [(DATASET_ID, "how many rows?")]
    assert client.closed >= 1


def test_question_is_stripped_before_it_is_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "   how many rows?   ")

    assert client.questions == [(DATASET_ID, "how many rows?")]


def test_answered_envelope_is_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(answer=_answered(text="There are 2 rows in total."))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    assert list(app.exception) == []
    assert any("2 rows in total" in markdown.value for markdown in app.markdown)
    subheaders = [subheader.value for subheader in app.subheader]
    assert "Answer" in subheaders
    assert "Verified result" in subheaders

    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Matched rows"] == "2"
    assert metrics["Result rows"] == "1"
    assert metrics["Operation"] == "count_rows"

    assert len(app.dataframe) == 1


def test_deterministic_fallback_is_labelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(answer=_answered(source="deterministic_fallback"))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    captions = " ".join(caption.value for caption in app.caption)
    assert "deterministically" in captions
    assert "written by the AI" not in captions


def test_ai_assisted_explanation_is_labelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(answer=_answered(source="ai_assisted"))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    captions = " ".join(caption.value for caption in app.caption)
    assert "written by the AI" in captions


def test_unsupported_question_shows_a_plain_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        answer=AskAnswer(status="unsupported", reason_code="ambiguous_question")
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "what does this data mean?")

    assert list(app.exception) == []
    messages = " ".join(item.value for item in app.warning)
    assert "ambiguous" in messages.lower()
    # A refusal is not an answer: no result table is rendered.
    assert len(app.dataframe) == 0


def test_empty_result_rows_are_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(answer=_answered(rows=(), truncated=False))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    assert any("no rows" in info.value.lower() for info in app.info)
    assert len(app.dataframe) == 0


def test_truncated_result_is_disclosed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(answer=_answered(truncated=True))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    captions = " ".join(caption.value for caption in app.caption)
    assert "first 100" in captions


def test_applied_filters_are_shown_without_bound_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        answer=_answered(filters=(AskFilter(column="region", operator="equals"),))
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    captions = " ".join(caption.value for caption in app.caption)
    assert "region equals" in captions


# ---------------------------------------------------------------------------
# Empty and duplicate submission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_blank_question_never_calls_the_api(
    monkeypatch: pytest.MonkeyPatch,
    question: str,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, question)

    assert client.questions == []
    assert any("Enter a question" in item.value for item in app.warning)


def test_second_submission_is_prevented_after_a_successful_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")
    assert len(client.questions) == 1

    # The form key rotates after an answer, so the next run builds a fresh form
    # rather than replaying the submitted one. That rotation is the duplicate
    # guard; a second click must therefore not re-send the question.
    assert app.session_state[state_module.ASK_NONCE] == 1
    app.button[0].click().run()

    assert len(client.questions) == 1


# ---------------------------------------------------------------------------
# API failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (FrontendError(ErrorKind.HTTP, status_code=502, code="ai_provider_error"),
         "model provider"),
        (FrontendError(ErrorKind.HTTP, status_code=504, code="ai_timeout"),
         "did not respond in time"),
        (FrontendError(ErrorKind.HTTP, status_code=422, code="ai_plan_unusable"),
         "could not be turned into a supported analysis"),
        (FrontendError(ErrorKind.HTTP, status_code=503, code="ai_capacity_reached"),
         "too many AI requests"),
        (FrontendError(ErrorKind.HTTP, status_code=404, code="dataset_not_found"),
         "no longer available"),
        (FrontendError(ErrorKind.INVALID_RESPONSE), "cannot read"),
        (FrontendError(ErrorKind.UNAVAILABLE), "not reachable"),
        (FrontendError(ErrorKind.TIMEOUT), "did not respond in time"),
    ],
)
def test_api_failures_show_a_safe_message(
    monkeypatch: pytest.MonkeyPatch,
    error: FrontendError,
    expected: str,
) -> None:
    client = _FakeClient(error=error)
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    assert list(app.exception) == []
    rendered = " ".join(item.value for item in app.error)
    assert expected in rendered, rendered
    assert len(app.dataframe) == 0


def test_disabled_ai_is_explained_actionably(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A 503 ``ai_disabled`` must tell the user what to change, not just fail."""

    client = _FakeClient(
        error=FrontendError(ErrorKind.HTTP, status_code=503, code="ai_disabled")
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    warnings = " ".join(item.value for item in app.warning)
    assert "DATAPILOT_AI_ENABLED" in warnings
    assert list(app.exception) == []


def test_internal_detail_is_never_rendered(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        error=FrontendError(
            ErrorKind.INVALID_RESPONSE, detail="ask status is not one the API defines"
        )
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    rendered = " ".join(item.value for item in app.error)
    assert "not one the API defines" not in rendered
    assert "Traceback" not in rendered


def test_client_is_closed_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient(error=FrontendError(ErrorKind.UNAVAILABLE))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "q")

    assert client.closed >= 1


def test_a_failed_question_renders_no_result_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A failure must not leave a result grid on screen.

    ``AppTest`` cannot re-submit a re-keyed form, so this asserts the single-run
    guarantee: the failing run renders an error and no answer, with no answer
    carried over from session state.
    """

    client = _FakeClient(
        error=FrontendError(ErrorKind.HTTP, status_code=502, code="ai_provider_error")
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    assert len(app.dataframe) == 0
    assert any("model provider" in item.value for item in app.error)
    # Nothing about the failed attempt is cached for a later render.
    assert state_module.LAST_ANSWER not in app.session_state or (
        app.session_state[state_module.LAST_ANSWER] is None
    )

# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------


def test_ask_nonce_is_namespaced_and_reset(monkeypatch: pytest.MonkeyPatch) -> None:
    assert state_module.ASK_NONCE.startswith(state_module.STATE_PREFIX)

    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    store[state_module.ASK_NONCE] = 5
    state_module.reset_state(store)

    assert store[state_module.ASK_NONCE] == 0


def test_ask_nonce_is_not_cleared_with_the_dataset() -> None:
    """Kept out of the active-dataset reset, like the other widget keys."""

    assert state_module.ASK_NONCE not in state_module.ACTIVE_DATASET_KEYS


def test_clearing_the_dataset_hides_the_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    assert len(app.text_area) == 1

    state_module.clear_active_dataset(app.session_state)
    app.run()

    assert list(app.exception) == []
    assert any("No dataset is active" in info.value for info in app.info)
    assert len(app.text_area) == 0
    assert len(app.dataframe) == 0


# ---------------------------------------------------------------------------
# Result persistence and dataset isolation
# ---------------------------------------------------------------------------


def test_the_answer_survives_a_rerun_without_asking_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")
    assert len(client.questions) == 1

    # A plain rerun (a chart hover, a sidebar interaction) must not lose the
    # result and must not re-send the question.
    app.run()

    assert list(app.exception) == []
    assert len(client.questions) == 1
    assert len(app.dataframe) == 1


def test_the_stored_answer_keeps_its_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")
    app.run()

    captions = " ".join(caption.value for caption in app.caption)
    assert "Question: how many rows?" in captions


def test_a_stored_answer_is_never_shown_for_another_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")
    assert len(app.dataframe) == 1

    other_id = "b" * 32
    app.session_state[state_module.DATASET_ID] = other_id
    app.session_state[state_module.DATASET_METADATA] = DatasetMetadata(
        dataset_id=other_id,
        filename="other.csv",
        file_type="csv",
        row_count=5,
        column_count=2,
        columns=(),
        created_at="2026-12-11T17:00:00+00:00",
        expires_at="2026-12-11T18:00:00+00:00",
    )
    app.run()

    assert list(app.exception) == []
    # The form is offered for the new dataset, but the old result is gone.
    assert len(app.text_area) == 1
    assert len(app.dataframe) == 0
    assert "Question: how many rows?" not in " ".join(
        caption.value for caption in app.caption
    )
    # It is hidden, not destroyed: switching back would still find it.
    stored = app.session_state[state_module.LAST_ANSWER]
    assert stored["dataset_id"] == DATASET_ID


def test_a_failed_question_clears_the_previous_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "first question")
    assert len(app.dataframe) == 1

    # The form was re-keyed after the answer; a rerun materialises the fresh,
    # empty form before the next question can be typed into it.
    app.run()
    client._error = FrontendError(
        ErrorKind.HTTP, status_code=502, code="ai_provider_error"
    )
    _ask(app, "second question")

    assert len(client.questions) == 2
    assert len(app.dataframe) == 0
    assert any("model provider" in item.value for item in app.error)


def test_the_schema_is_fetched_once_per_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "first question")
    app.run()
    _ask(app, "second question")

    assert len(client.questions) == 2
    assert client.schema_calls == [DATASET_ID]


def test_a_schema_failure_does_not_block_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(schema_error=FrontendError(ErrorKind.UNAVAILABLE))
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    assert list(app.exception) == []
    assert len(app.dataframe) == 1
    assert list(app.error) == []


# ---------------------------------------------------------------------------
# History recording
# ---------------------------------------------------------------------------


def test_a_successful_answer_is_recorded_in_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    history = app.session_state[state_module.ANALYSIS_HISTORY]
    assert len(history) == 1
    entry = history[0]
    assert entry.question == "how many rows?"
    assert entry.dataset_id == DATASET_ID
    assert entry.dataset_filename == "sales.csv"
    assert entry.answer.answered is True


def test_a_rerun_does_not_duplicate_the_history_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")
    app.run()

    assert len(app.session_state[state_module.ANALYSIS_HISTORY]) == 1
    assert len(client.questions) == 1


def test_a_second_question_adds_a_second_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "first question")
    app.run()
    _ask(app, "second question")

    history = app.session_state[state_module.ANALYSIS_HISTORY]
    assert [entry.question for entry in history] == [
        "second question",
        "first question",
    ]


def test_an_unsupported_answer_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        answer=AskAnswer(status="unsupported", reason_code="ambiguous_question")
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "what does this mean?")

    assert app.session_state[state_module.ANALYSIS_HISTORY] == []


def test_a_failed_request_is_not_recorded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        error=FrontendError(ErrorKind.HTTP, status_code=502, code="ai_provider_error")
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    assert app.session_state[state_module.ANALYSIS_HISTORY] == []


def test_history_survives_clearing_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")

    state_module.clear_active_dataset(app.session_state)
    app.run()

    assert list(app.exception) == []
    assert len(app.session_state[state_module.ANALYSIS_HISTORY]) == 1


def test_generic_plan_builder_runs_without_an_ai_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    assert "Deterministic Plan Builder" in [s.value for s in app.subheader]
    run_button = next(
        button for button in app.button if button.label == "Run deterministic plan"
    )
    run_button.click().run()

    assert list(app.exception) == []
    assert client.questions == []
    assert client.analysis_plans == [(DATASET_ID, {"operation": "count_rows"})]
    stored = app.session_state[state_module.PLAN_BUILDER_RESULT]
    assert stored["dataset_id"] == DATASET_ID
    assert "Deterministic demo result" in [s.value for s in app.subheader]


def test_ai_question_clears_stale_plan_builder_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    app.session_state[state_module.PLAN_BUILDER_RESULT] = {
        "dataset_id": DATASET_ID,
        "plan": {"operation": "count_rows"},
        "result": _deterministic(),
    }

    _ask(app, "how many rows?")

    assert list(app.exception) == []
    assert app.session_state[state_module.PLAN_BUILDER_RESULT] is None


def _seed_stale_plan_builder_result(app: AppTest) -> None:
    app.session_state[state_module.PLAN_BUILDER_RESULT] = {
        "dataset_id": DATASET_ID,
        "plan": {"operation": "count_rows"},
        "result": _deterministic(),
    }


def _plan_builder_run_button(app: AppTest):
    return next(
        button for button in app.button if button.label == "Run deterministic plan"
    )


def test_failed_plan_builder_submission_clears_stale_result_locally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    def reject_plan(*_args: object, **_kwargs: object) -> None:
        raise analyst.plan_builder_module.PlanBuilderError("bad test plan")

    monkeypatch.setattr(analyst.plan_builder_module, "build_plan", reject_plan)
    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _seed_stale_plan_builder_result(app)

    _plan_builder_run_button(app).click().run()

    assert list(app.exception) == []
    assert any("bad test plan" in item.value for item in app.error)
    assert app.session_state[state_module.PLAN_BUILDER_RESULT] is None
    assert "Deterministic demo result" not in [s.value for s in app.subheader]


def test_failed_plan_builder_submission_clears_stale_result_on_api_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        analysis_error=FrontendError(ErrorKind.UNAVAILABLE)
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _seed_stale_plan_builder_result(app)

    _plan_builder_run_button(app).click().run()

    assert list(app.exception) == []
    assert len(app.error) >= 1
    assert client.analysis_plans == [(DATASET_ID, {"operation": "count_rows"})]
    assert app.session_state[state_module.PLAN_BUILDER_RESULT] is None
    assert "Deterministic demo result" not in [s.value for s in app.subheader]


# ---------------------------------------------------------------------------
# Conversation context display and clearing
# ---------------------------------------------------------------------------


def test_conversation_turns_are_shown_for_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.turns[DATASET_ID] = (
        ConversationTurn(question="Which region is largest?", assistant="{}"),
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    captions = " ".join(caption.value for caption in app.caption)
    assert "Which region is largest?" in captions
    assert any(button.label == "Clear conversation" for button in app.button)


def test_clearing_conversation_keeps_history_and_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.turns[DATASET_ID] = (
        ConversationTurn(question="first question", assistant="{}"),
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    _ask(app, "how many rows?")
    assert len(app.session_state[state_module.ANALYSIS_HISTORY]) == 1

    app.run()
    clear_button = next(
        button for button in app.button if button.label == "Clear conversation"
    )
    clear_button.click().run()

    assert list(app.exception) == []
    assert client.cleared == [DATASET_ID]
    stored_conversation = app.session_state[state_module.CONVERSATION]
    assert stored_conversation is None or stored_conversation.get("turns") == ()
    assert app.session_state[state_module.LAST_ANSWER] is None
    assert len(app.session_state[state_module.ANALYSIS_HISTORY]) == 1
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID


def test_dataset_switch_hides_previous_conversation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.turns[DATASET_ID] = (
        ConversationTurn(question="old dataset question", assistant="{}"),
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    assert "old dataset question" in " ".join(c.value for c in app.caption)

    other_id = "b" * 32
    app.session_state[state_module.DATASET_ID] = other_id
    app.session_state[state_module.DATASET_METADATA] = DatasetMetadata(
        dataset_id=other_id,
        filename="other.csv",
        file_type="csv",
        row_count=5,
        column_count=2,
        columns=(),
        created_at="2026-12-11T17:00:00+00:00",
        expires_at="2026-12-11T18:00:00+00:00",
    )
    app.run()

    assert "old dataset question" not in " ".join(c.value for c in app.caption)


def test_conversation_fetch_failure_does_not_block_the_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        conversation_error=FrontendError(ErrorKind.UNAVAILABLE)
    )
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    assert len(app.text_area) == 1
    assert len(app.error) == 0
