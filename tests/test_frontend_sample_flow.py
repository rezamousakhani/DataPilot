"""Sample loading, dataset download, guided questions, and deterministic demos.

Driven through Streamlit's real ``AppTest`` harness with stand-in clients, so
the views are exercised exactly as a user would. The backend is not involved:
the API client is replaced and every call it receives is asserted.
"""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import sample_guidance as sample_guidance_module
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import (
    AnalysisExecution,
    AnalysisPlanValidation,
    AskAnalysis,
    AskAnswer,
    AskExplanation,
    DatasetColumn,
    DatasetColumnSchema,
    DatasetDownload,
    DatasetMetadata,
    DatasetSchema,
    DeterministicAnalysis,
)
from frontend.errors import ErrorKind, FrontendError
from frontend.views import analyst, upload

DATASET_ID = "a" * 32
OTHER_ID = "b" * 32

UPLOAD_SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import upload\n"
    "upload.render()\n"
)

ANALYST_SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import analyst\n"
    "analyst.render()\n"
)


def _metadata(dataset_id: str = DATASET_ID, filename: str = "retail_sales.csv"):
    return DatasetMetadata(
        dataset_id=dataset_id,
        filename=filename,
        file_type="csv",
        row_count=182,
        column_count=11,
        columns=(
            DatasetColumn(name="region", data_type="object"),
            DatasetColumn(name="sales_amount", data_type="float64"),
        ),
        created_at="2026-12-15T10:00:00+00:00",
        expires_at="2026-12-15T11:00:00+00:00",
    )


def _schema(dataset_id: str = DATASET_ID) -> DatasetSchema:
    return DatasetSchema(
        dataset_id=dataset_id,
        row_count=182,
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="sales_amount", kind="numeric"),
        ),
    )


def _answer() -> AskAnswer:
    return AskAnswer(
        status="answered",
        analysis=AskAnalysis(
            operation="count_rows",
            columns_used=(),
            group_by=(),
            filters_applied=(),
            source_row_count=182,
            matched_row_count=182,
            result_row_count=1,
            rows=({"row_count": 182},),
            truncated=False,
            row_limit=100,
            evidence=("The stored snapshot contains 182 rows.",),
            limitations=("Results describe the stored snapshot.",),
        ),
        explanation=AskExplanation(
            text="There are 182 rows.", source="ai_assisted", verified=True
        ),
    )


def _demo_result(dataset_id: str = DATASET_ID) -> DeterministicAnalysis:
    analysis = AskAnalysis(
        operation="group_by",
        columns_used=("region", "sales_amount"),
        group_by=("region",),
        filters_applied=(),
        source_row_count=182,
        matched_row_count=182,
        result_row_count=2,
        rows=(
            {"region": "South", "sum_sales_amount": 22670.57},
            {"region": "North", "sum_sales_amount": 21000.0},
        ),
        truncated=False,
        row_limit=10,
        evidence=("Computed by the analysis engine.",),
        limitations=("Results describe the stored snapshot.",),
    )
    execution = AnalysisExecution(
        engine="duckdb",
        duration_ms=4.2,
        sql='SELECT "region", SUM("sales_amount") FROM dataset GROUP BY "region"',
        parameter_count=0,
        row_limit=10,
        truncated=False,
    )
    return DeterministicAnalysis(
        dataset_id=dataset_id, analysis=analysis, execution=execution
    )


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _seed_sample(app: AppTest, sample_id: str = "retail_sales") -> AppTest:
    sample = samples_module.get_sample(sample_id)
    assert sample is not None
    state_module.set_active_dataset(DATASET_ID, _metadata(), app.session_state)
    state_module.set_sample_lineage(DATASET_ID, sample.sample_id, app.session_state)
    state_module.set_active_sample(sample.sample_id, DATASET_ID, app.session_state)
    state_module.set_sample_guidance(
        sample_guidance_module.SampleGuidance(
            dataset_id=DATASET_ID,
            sample_id=sample.sample_id,
            question_texts=tuple(item.text for item in sample.questions),
            total_questions=len(sample.questions),
        ).as_dict(),
        app.session_state,
    )
    return app


# ---------------------------------------------------------------------------
# Upload view: samples
# ---------------------------------------------------------------------------


class _UploadClient:
    def __init__(
        self,
        *,
        upload_error: FrontendError | None = None,
        download: DatasetDownload | None = None,
        download_error: FrontendError | None = None,
        validation_valid: bool = True,
    ) -> None:
        self._upload_error = upload_error
        self._download = download
        self._download_error = download_error
        self._validation_valid = validation_valid
        self.uploads: list[tuple[str, bytes]] = []
        self.downloads: list[tuple[str, str]] = []
        self.validations: list[tuple[str, dict[str, Any]]] = []
        self.closed = 0

    def __enter__(self) -> "_UploadClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed += 1

    def upload_dataset(self, filename: str, content: bytes) -> DatasetMetadata:
        self.uploads.append((filename, content))
        if self._upload_error is not None:
            raise self._upload_error
        return _metadata(filename=filename)

    def download_dataset(
        self, dataset_id: str, file_format: str = "csv"
    ) -> DatasetDownload:
        self.downloads.append((dataset_id, file_format))
        if self._download_error is not None:
            raise self._download_error
        assert self._download is not None
        return self._download

    def validate_analysis_plan(
        self, dataset_id: str, plan: dict[str, Any]
    ) -> AnalysisPlanValidation:
        self.validations.append((dataset_id, plan))
        return AnalysisPlanValidation(
            dataset_id=dataset_id, valid=self._validation_valid
        )


def test_sample_section_lists_all_three_samples() -> None:
    app = AppTest.from_string(UPLOAD_SCRIPT).run()

    assert list(app.exception) == []
    rendered = " ".join(
        [*[item.value for item in app.markdown], *[item.value for item in app.caption]]
    )
    for sample in samples_module.SAMPLE_DATASETS:
        assert sample.title in rendered
    for sample in samples_module.SAMPLE_DATASETS:
        assert any(button.label == f"Load {sample.title}" for button in app.button)


def test_loading_a_sample_uses_the_normal_upload_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient()
    monkeypatch.setattr(upload, "ApiClient", lambda: client)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None

    app = AppTest.from_string(UPLOAD_SCRIPT).run()
    _button(app, "Load Retail Sales").click().run()

    assert list(app.exception) == []
    assert client.uploads == [(sample.filename, sample.content())]
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID
    assert app.session_state[state_module.ACTIVE_SAMPLE] == {
        "dataset_id": DATASET_ID,
        "sample_id": "retail_sales",
    }
    assert any("Loaded as the active dataset" in item.value for item in app.success)
    assert any("retail_sales.csv is ready" in item.value for item in app.success)
    loaded = _button(app, "Sample loaded")
    assert loaded.disabled is True
    # The already-loaded sample cannot be submitted a second time.
    assert len([b for b in app.button if b.label == "Load Retail Sales"]) == 0


def test_sample_load_validates_all_plans_and_caches_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient()
    monkeypatch.setattr(upload, "ApiClient", lambda: client)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None

    app = AppTest.from_string(UPLOAD_SCRIPT).run()
    _button(app, "Load Retail Sales").click().run()

    assert [dataset_id for dataset_id, _plan in client.validations] == [
        DATASET_ID
    ] * len(sample.questions)
    guidance = state_module.sample_guidance(DATASET_ID, app.session_state)
    assert guidance is not None
    assert guidance["sample_id"] == sample.sample_id
    assert guidance["question_texts"] == [
        question.text for question in sample.questions
    ]
    assert state_module.sample_id_for_lineage(DATASET_ID, app.session_state) == (
        sample.sample_id
    )

    app.run()

    # Rerenders reuse the cached guidance; they do not revalidate every plan.
    assert len(client.validations) == len(sample.questions)


def test_sample_load_validation_failure_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient(validation_valid=False)
    monkeypatch.setattr(upload, "ApiClient", lambda: client)

    app = AppTest.from_string(UPLOAD_SCRIPT).run()
    _button(app, "Load Retail Sales").click().run()

    assert list(app.exception) == []
    assert app.session_state[state_module.ACTIVE_SAMPLE] is None
    guidance = state_module.sample_guidance(DATASET_ID, app.session_state)
    assert guidance is not None
    assert guidance["sample_id"] is None
    assert guidance["question_texts"] == []
    assert "cleared" in (guidance["notice"] or "")
    assert state_module.sample_id_for_lineage(DATASET_ID, app.session_state) == (
        "retail_sales"
    )


def test_sample_load_failure_is_reported_and_leaves_no_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient(
        upload_error=FrontendError(
            ErrorKind.HTTP, status_code=413, code="upload_too_large"
        )
    )
    monkeypatch.setattr(upload, "ApiClient", lambda: client)

    app = AppTest.from_string(UPLOAD_SCRIPT).run()
    _button(app, "Load Retail Sales").click().run()

    assert list(app.exception) == []
    assert any("larger than the server allows" in item.value for item in app.error)
    assert app.session_state[state_module.DATASET_ID] is None
    assert app.session_state[state_module.ACTIVE_SAMPLE] is None


def test_loading_another_sample_switches_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient()
    monkeypatch.setattr(upload, "ApiClient", lambda: client)

    app = AppTest.from_string(UPLOAD_SCRIPT).run()
    _button(app, "Load Retail Sales").click().run()
    _button(app, "Load Support Operations").click().run()

    assert [name for name, _content in client.uploads] == [
        "retail_sales.csv",
        "support_operations.csv",
    ]
    assert app.session_state[state_module.ACTIVE_SAMPLE]["sample_id"] == (
        "support_operations"
    )
    assert any("support_operations.csv is ready" in item.value for item in app.success)


# ---------------------------------------------------------------------------
# Upload view: dataset snapshot download
# ---------------------------------------------------------------------------


def _download(file_format: str = "csv") -> DatasetDownload:
    return DatasetDownload(
        dataset_id=DATASET_ID,
        file_format=file_format,
        filename=f"retail_sales.{file_format}",
        media_type="text/csv" if file_format == "csv" else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        data=b"region,sales_amount\nSouth,10\n",
    )


def _seeded_upload_app(monkeypatch: pytest.MonkeyPatch, client: _UploadClient) -> AppTest:
    monkeypatch.setattr(upload, "ApiClient", lambda: client)
    app = AppTest.from_string(UPLOAD_SCRIPT)
    state_module.set_active_dataset(DATASET_ID, _metadata(), app.session_state)
    return app.run()


def test_prepare_download_fetches_the_snapshot_then_offers_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient(download=_download("csv"))
    app = _seeded_upload_app(monkeypatch, client)

    assert len(app.get("download_button")) == 0
    _button(app, "Prepare download").click().run()

    assert list(app.exception) == []
    assert client.downloads == [(DATASET_ID, "csv")]
    downloads = app.get("download_button")
    assert len(downloads) == 1
    assert downloads[0].proto.label == "Download retail_sales.csv"
    assert downloads[0].proto.url.endswith(".csv")
    stored = app.session_state[state_module.DATASET_EXPORT]
    assert stored["dataset_id"] == DATASET_ID
    assert stored["file_format"] == "csv"


def test_changing_the_export_format_requires_a_fresh_prepare(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient(download=_download("xlsx"))
    app = _seeded_upload_app(monkeypatch, client)

    _button(app, "Prepare download").click().run()
    assert client.downloads == [(DATASET_ID, "csv")]

    app.selectbox[0].set_value("xlsx").run()
    # The stored CSV download no longer matches the selected format.
    assert len(app.get("download_button")) == 0

    _button(app, "Prepare download").click().run()
    assert client.downloads == [(DATASET_ID, "csv"), (DATASET_ID, "xlsx")]
    downloads = app.get("download_button")
    assert len(downloads) == 1
    assert downloads[0].proto.label == "Download retail_sales.xlsx"


def test_download_failure_is_reported_without_offering_a_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _UploadClient(download_error=FrontendError(ErrorKind.UNAVAILABLE))
    app = _seeded_upload_app(monkeypatch, client)

    _button(app, "Prepare download").click().run()

    assert list(app.exception) == []
    assert any("not reachable" in item.value for item in app.error)
    assert len(app.get("download_button")) == 0
    assert app.session_state[state_module.DATASET_EXPORT] is None


# ---------------------------------------------------------------------------
# Analyst view: guided questions and deterministic demo
# ---------------------------------------------------------------------------


class _AnalystClient:
    def __init__(
        self,
        *,
        answer: AskAnswer | None = None,
        ask_error: FrontendError | None = None,
        demo: DeterministicAnalysis | None = None,
        run_error: FrontendError | None = None,
    ) -> None:
        self._answer = answer or _answer()
        self._ask_error = ask_error
        self._demo = demo or _demo_result()
        self._run_error = run_error
        self.questions: list[tuple[str, str]] = []
        self.runs: list[tuple[str, dict[str, Any]]] = []
        self.schema_calls: list[str] = []
        self.closed = 0

    def __enter__(self) -> "_AnalystClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed += 1

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        self.schema_calls.append(dataset_id)
        return _schema(dataset_id)

    def ask_dataset(self, dataset_id: str, question: str) -> AskAnswer:
        self.questions.append((dataset_id, question))
        if self._ask_error is not None:
            raise self._ask_error
        return self._answer

    def run_analysis(
        self, dataset_id: str, plan: dict[str, Any]
    ) -> DeterministicAnalysis:
        self.runs.append((dataset_id, dict(plan)))
        if self._run_error is not None:
            raise self._run_error
        return self._demo


def _sample_app(
    monkeypatch: pytest.MonkeyPatch,
    client: _AnalystClient,
    sample_id: str = "retail_sales",
) -> AppTest:
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)
    app = AppTest.from_string(ANALYST_SCRIPT)
    _seed_sample(app, sample_id)
    return app.run()


def test_sample_questions_are_offered_without_displacing_the_ai_form(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None

    assert list(app.exception) == []
    assert "Example questions" in [subheader.value for subheader in app.subheader]
    assert app.button[0].label == "Ask"
    assert [option for option in app.selectbox[0].options] == [
        question.text for question in sample.questions
    ]
    assert any(b.label == "Use selected question" for b in app.button)
    assert any(b.label == "Run deterministic demo" for b in app.button)
    # Merely rendering the page must not call the deterministic endpoint.
    assert client.runs == []


def test_selecting_an_example_question_populates_the_question_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    chosen = sample.questions[2].text

    app.selectbox[0].set_value(chosen).run()

    assert list(app.exception) == []
    assert app.text_area[0].value == chosen
    assert client.questions == []
    # The one-shot draft was consumed by the render that prefilled the box.
    assert app.session_state.get(state_module.ASK_DRAFT) is None


def test_use_selected_question_button_refills_the_box(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    first = sample.questions[0].text
    second = sample.questions[1].text

    # The selector starts on the first question; the box is still empty until
    # the explicit button is used.
    assert app.selectbox[0].value == first
    assert app.text_area[0].value == ""

    _button(app, "Use selected question").click().run()
    assert list(app.exception) == []
    assert app.text_area[0].value == first

    app.selectbox[0].set_value(second).run()
    assert app.text_area[0].value == second

    # The button refills the current selection after the box was re-keyed by
    # an earlier question submission.
    _button(app, "Use selected question").click().run()
    assert app.text_area[0].value == second


def test_deterministic_demo_runs_the_selected_plan_and_is_labelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    question = sample.questions[0]

    app.selectbox[0].set_value(question.text).run()
    _button(app, "Run deterministic demo").click().run()

    assert list(app.exception) == []
    assert client.runs == [(DATASET_ID, question.plan_payload())]
    assert client.questions == []

    subheaders = [subheader.value for subheader in app.subheader]
    assert "Deterministic demo result" in subheaders
    assert "Answer" not in subheaders
    infos = " ".join(info.value for info in app.info)
    assert "Deterministic Demo" in infos
    assert "No language model" in infos
    assert any("Question: " + question.text in c.value for c in app.caption)

    # Verified result, chart/table, and the inspectable plan and SQL.
    assert len(app.dataframe) == 1
    assert len(app.get("download_button")) == 1
    assert len(app.get("json")) == 1
    assert any("SELECT" in code.value for code in app.code)

    stored = app.session_state[state_module.DEMO_RESULT]
    assert stored["dataset_id"] == DATASET_ID
    assert stored["result"].dataset_id == DATASET_ID
    assert app.session_state[state_module.LAST_ANSWER] is None


def test_curated_demo_clears_stale_plan_builder_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)
    app.session_state[state_module.PLAN_BUILDER_RESULT] = {
        "dataset_id": DATASET_ID,
        "plan": {"operation": "count_rows"},
        "result": None,
    }

    _button(app, "Run deterministic demo").click().run()

    assert list(app.exception) == []
    assert client.runs
    assert app.session_state[state_module.PLAN_BUILDER_RESULT] is None


def test_deterministic_demo_failure_is_reported_safely(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient(run_error=FrontendError(ErrorKind.UNAVAILABLE))
    app = _sample_app(monkeypatch, client)

    _button(app, "Run deterministic demo").click().run()

    assert list(app.exception) == []
    assert any("not reachable" in item.value for item in app.error)
    assert len(app.dataframe) == 0
    assert app.session_state[state_module.DEMO_RESULT]["error"] is not None


def test_ai_disabled_points_to_the_deterministic_demos(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient(
        ask_error=FrontendError(ErrorKind.HTTP, status_code=503, code="ai_disabled")
    )
    app = _sample_app(monkeypatch, client)

    app.text_area[0].set_value("What is the total sales by region?")
    _button(app, "Ask").click().run()

    assert list(app.exception) == []
    warnings = " ".join(item.value for item in app.warning)
    assert "switched off" in warnings
    captions = " ".join(item.value for item in app.caption)
    assert "deterministic demos without an AI key" in captions
    # The guided questions remain available after the AI refusal.
    assert "Example questions" in [subheader.value for subheader in app.subheader]
    assert len(app.get("download_button")) == 0


def test_ai_answer_and_deterministic_demo_replace_each_other(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)

    app.text_area[0].set_value("how many rows?")
    _button(app, "Ask").click().run()
    assert app.session_state[state_module.LAST_ANSWER] is not None
    assert "Answer" in [subheader.value for subheader in app.subheader]

    _button(app, "Run deterministic demo").click().run()
    assert app.session_state[state_module.LAST_ANSWER] is None
    assert "Answer" not in [subheader.value for subheader in app.subheader]
    assert "Deterministic demo result" in [s.value for s in app.subheader]

    app.text_area[0].set_value("how many rows?")
    _button(app, "Ask").click().run()
    assert app.session_state[state_module.DEMO_RESULT] is None
    assert "Deterministic demo result" not in [s.value for s in app.subheader]
    assert "Answer" in [s.value for s in app.subheader]


def test_the_question_box_is_empty_again_after_an_answered_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)

    app.selectbox[0].set_value("How many orders are in the dataset?").run()
    assert app.text_area[0].value == "How many orders are in the dataset?"
    _button(app, "Ask").click().run()

    assert client.questions == [(DATASET_ID, "How many orders are in the dataset?")]
    app.run()
    assert app.text_area[0].value == ""


def test_a_derived_dataset_is_not_treated_as_the_sample(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    app = _sample_app(monkeypatch, client)

    # Opening a derived version changes the dataset id; the sample tag remains
    # keyed to the original id and must not apply to the new one.
    state_module.set_active_dataset(
        OTHER_ID, _metadata(OTHER_ID, "retail_sales-prepared.csv"), app.session_state
    )
    app.run()

    assert list(app.exception) == []
    assert "Example questions" not in [s.value for s in app.subheader]
    assert not any(b.label == "Run deterministic demo" for b in app.button)


def test_non_sample_datasets_do_not_show_example_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _AnalystClient()
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)
    app = AppTest.from_string(ANALYST_SCRIPT)
    state_module.set_active_dataset(DATASET_ID, _metadata(), app.session_state)
    app.run()

    assert list(app.exception) == []
    assert "Example questions" not in [s.value for s in app.subheader]
    assert "Guided question" not in [selectbox.label for selectbox in app.selectbox]
