"""Validated sample guidance across prepared dataset versions."""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import sample_guidance as guidance_module
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import (
    AnalysisPlanValidation,
    DatasetColumn,
    DatasetColumnSchema,
    DatasetMetadata,
    DatasetSchema,
)
from frontend.errors import FrontendError, ErrorKind
from frontend.views import analyst

DATASET_ID = "a" * 32
DERIVED_ID = "b" * 32
SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import analyst\n"
    "analyst.render()\n"
)


class _ValidationClient:
    """Only exposes plan validation and schema; any analysis call would fail."""

    def __init__(self, results: list[bool] | None = None, *, fail: bool = False) -> None:
        self.results = results or []
        self.fail = fail
        self.calls: list[str] = []

    def __enter__(self) -> "_ValidationClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        return None

    def validate_analysis_plan(
        self, dataset_id: str, plan: dict[str, Any]
    ) -> AnalysisPlanValidation:
        self.calls.append(dataset_id)
        if self.fail:
            raise FrontendError(ErrorKind.UNAVAILABLE, detail="offline")
        index = len(self.calls) - 1
        valid = self.results[index] if index < len(self.results) else True
        return AnalysisPlanValidation(dataset_id=dataset_id, valid=valid)

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        return DatasetSchema(
            dataset_id=dataset_id,
            row_count=2,
            columns=(
                DatasetColumnSchema(name="region", kind="string"),
                DatasetColumnSchema(name="sales_amount", kind="numeric"),
            ),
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
            DatasetColumn(name="sales_amount", data_type="float64"),
        ),
        created_at="2026-12-15T12:00:00+00:00",
        expires_at="2026-12-15T13:00:00+00:00",
    )


def test_all_compatible_questions_survive_a_derived_version() -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    client = _ValidationClient([True] * len(sample.questions))

    guidance = guidance_module.resolve(client, DERIVED_ID, sample.sample_id)

    assert guidance.sample_id == sample.sample_id
    assert guidance.question_texts == tuple(q.text for q in sample.questions)
    assert guidance.notice is None
    assert len(client.calls) == len(sample.questions)


def test_only_compatible_questions_are_exposed() -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    results = [True, False, True, True, True, True]
    client = _ValidationClient(results)

    guidance = guidance_module.resolve(client, DERIVED_ID, sample.sample_id)

    assert guidance.sample_id == sample.sample_id
    assert len(guidance.question_texts) == len(results) - results.count(False)
    assert guidance.notice is not None
    assert "5 of 6" in guidance.notice


def test_no_compatible_questions_clears_guidance() -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    client = _ValidationClient([False] * len(sample.questions))

    guidance = guidance_module.resolve(client, DERIVED_ID, sample.sample_id)

    assert guidance.sample_id is None
    assert guidance.question_texts == ()
    assert guidance.notice is not None
    assert "cleared" in guidance.notice


def test_validation_failure_clears_guidance_safely() -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    client = _ValidationClient(fail=True)

    guidance = guidance_module.resolve(client, DERIVED_ID, sample.sample_id)

    assert guidance.sample_id is None
    assert guidance.question_texts == ()
    assert "could not be checked" in (guidance.notice or "")


def _render_analyst(
    client: _ValidationClient,
    monkeypatch: pytest.MonkeyPatch,
) -> AppTest:
    monkeypatch.setattr(analyst, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    return app


def test_analyst_shows_only_guided_questions_marked_valid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    first = sample.questions[0].text
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_active_sample(sample.sample_id, DATASET_ID, app.session_state)
    state_module.set_sample_guidance(
        guidance_module.SampleGuidance(
            dataset_id=DATASET_ID,
            sample_id=sample.sample_id,
            question_texts=(first,),
            total_questions=len(sample.questions),
            notice="Showing 1 of 6 guided questions that still match this version.",
        ).as_dict(),
        app.session_state,
    )

    app.run()

    assert list(app.exception) == []
    guided = next(select for select in app.selectbox if select.label == "Guided question")
    assert list(guided.options) == [first]
    assert any("Showing 1 of 6" in info.value for info in app.info)


def _assert_no_guided_questions(app: AppTest) -> None:
    assert "Example questions" not in [item.value for item in app.subheader]
    assert "Guided question" not in [item.label for item in app.selectbox]
    assert "Run deterministic demo" not in [item.label for item in app.button]


def test_analyst_fails_closed_when_guidance_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_active_sample("retail_sales", DATASET_ID, app.session_state)

    app.run()

    assert list(app.exception) == []
    _assert_no_guided_questions(app)
    assert any("could not be verified" in item.value for item in app.info)


def test_analyst_fails_closed_when_guidance_sample_is_mismatched(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_active_sample("retail_sales", DATASET_ID, app.session_state)
    state_module.set_sample_guidance(
        {
            "dataset_id": DATASET_ID,
            "sample_id": "support_operations",
            "question_texts": ["How many orders are in the dataset?"],
            "total_questions": 6,
        },
        app.session_state,
    )

    app.run()

    assert list(app.exception) == []
    _assert_no_guided_questions(app)
    assert any("do not belong" in item.value for item in app.info)


def test_analyst_fails_closed_when_guidance_is_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_active_sample("retail_sales", DATASET_ID, app.session_state)
    state_module.set_sample_guidance(
        {
            "dataset_id": DATASET_ID,
            "sample_id": "retail_sales",
            "question_texts": "not-a-list",
            "total_questions": 6,
        },
        app.session_state,
    )

    app.run()

    assert list(app.exception) == []
    _assert_no_guided_questions(app)
    assert any("could not be read" in item.value for item in app.info)


def test_analyst_fails_closed_when_guidance_total_is_inconsistent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_active_sample(sample.sample_id, DATASET_ID, app.session_state)
    state_module.set_sample_guidance(
        {
            "dataset_id": DATASET_ID,
            "sample_id": sample.sample_id,
            "question_texts": [sample.questions[0].text],
            "total_questions": len(sample.questions) - 1,
        },
        app.session_state,
    )

    app.run()

    assert list(app.exception) == []
    _assert_no_guided_questions(app)
    assert any("could not be read" in item.value for item in app.info)


def test_analyst_fails_closed_when_guidance_has_excessive_questions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    texts = [question.text for question in sample.questions]
    texts.append(sample.questions[0].text)
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_active_sample(sample.sample_id, DATASET_ID, app.session_state)
    state_module.set_sample_guidance(
        {
            "dataset_id": DATASET_ID,
            "sample_id": sample.sample_id,
            "question_texts": texts,
            "total_questions": len(sample.questions),
        },
        app.session_state,
    )

    app.run()

    assert list(app.exception) == []
    _assert_no_guided_questions(app)
    assert any("could not be read" in item.value for item in app.info)


def test_analyst_reports_cleared_sample_guidance(monkeypatch: pytest.MonkeyPatch) -> None:
    app = _render_analyst(_ValidationClient(), monkeypatch)
    state_module.set_sample_guidance(
        guidance_module.SampleGuidance(
            dataset_id=DATASET_ID,
            sample_id=None,
            question_texts=(),
            total_questions=6,
            notice="Sample guidance was cleared.",
        ).as_dict(),
        app.session_state,
    )

    app.run()

    assert list(app.exception) == []
    assert any("Sample guidance was cleared." in info.value for info in app.info)
    assert "Example questions" not in [subheader.value for subheader in app.subheader]
