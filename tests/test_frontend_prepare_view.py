"""Preparation workspace: rendering, plan building, preview, and apply.

Driven through Streamlit's ``AppTest`` harness with a stand-in client, so the
tests exercise the same code path a user does and record the exact calls made.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import prepare
from frontend import state as state_module
from frontend.api_client import (
    AnalysisPlanValidation,
    CategoricalStatistics,
    ColumnQuality,
    CorrelationSummary,
    DatasetColumn,
    DatasetColumnSchema,
    DatasetMetadata,
    DatasetSchema,
    DatasetVersion,
    DatasetVersions,
    DuplicateSummary,
    FrequentValue,
    MissingSummary,
    PreparationApplyResult,
    PreparationEffect,
    PreparationPreview,
    PreparationProposal,
    PreviewDimensions,
    QualityReport,
    QualityWarning,
)
from frontend.errors import ErrorKind, FrontendError
from frontend.views import prepare as view

DATASET_ID = "a" * 32
DERIVED_ID = "b" * 32
OPERATION_ID = "c" * 32
PLAN_HASH = "d" * 64

SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import prepare\n"
    "prepare.render()\n"
)

PLAN: dict[str, Any] = {
    "version": 1,
    "operations": [{"kind": "drop_duplicates", "columns": None}],
}


def _metadata(dataset_id: str = DATASET_ID) -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=dataset_id,
        filename="sales.csv",
        file_type="csv",
        row_count=4,
        column_count=2,
        columns=(
            DatasetColumn(name="region", data_type="str"),
            DatasetColumn(name="score", data_type="int64"),
        ),
        created_at="2026-12-13T12:00:00+00:00",
        expires_at="2026-12-13T13:00:00+00:00",
    )


def _quality() -> QualityReport:
    return QualityReport(
        dataset_id=DATASET_ID,
        row_count=4,
        column_count=2,
        missing=MissingSummary(
            total_cells=8,
            missing_cells=1,
            missing_percentage=12.5,
            columns_with_missing=1,
            complete_columns=1,
        ),
        duplicates=DuplicateSummary(
            duplicate_rows=1, duplicate_percentage=25.0
        ),
        columns=(
            ColumnQuality(
                name="region",
                data_type="string",
                missing_count=0,
                missing_percentage=0.0,
                numeric_statistics=None,
                categorical_statistics=CategoricalStatistics(
                    unique_count=2,
                    most_frequent_values=(FrequentValue(value="north", count=3),),
                ),
                outlier_summary=None,
            ),
            ColumnQuality(
                name="score",
                data_type="integer",
                missing_count=1,
                missing_percentage=25.0,
                numeric_statistics=None,
                categorical_statistics=None,
                outlier_summary=None,
            ),
        ),
        correlation=CorrelationSummary(available=False, columns=(), truncated=False),
        warnings=(
            QualityWarning(
                code="fully_missing_column",
                message="Column 'note' contains no values.",
                column="note",
            ),
        ),
    )


def _schema() -> DatasetSchema:
    return DatasetSchema(
        dataset_id=DATASET_ID,
        row_count=4,
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="score", kind="numeric"),
        ),
    )


def _preview() -> PreparationPreview:
    return PreparationPreview(
        dataset_id=DATASET_ID,
        plan_hash=PLAN_HASH,
        source=PreviewDimensions(row_count=4, column_count=2),
        result=PreviewDimensions(row_count=3, column_count=2),
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="score", kind="numeric"),
        ),
        rows=(
            {"region": "north", "score": 10},
            {"region": "south", "score": 20},
        ),
        returned_rows=2,
        truncated=True,
        effects=(
            PreparationEffect(
                kind="drop_duplicates",
                rows_before=4,
                rows_after=3,
                columns_before=("region", "score"),
                columns_after=("region", "score"),
            ),
        ),
        warnings=(),
    )


def _apply_result(*, created: bool) -> PreparationApplyResult:
    return PreparationApplyResult(
        dataset_id=DERIVED_ID,
        parent_dataset_id=DATASET_ID,
        plan_hash=PLAN_HASH,
        operation_id=OPERATION_ID,
        created=created,
        source=PreviewDimensions(row_count=4, column_count=2),
        result=PreviewDimensions(row_count=3, column_count=2),
        effects=(
            PreparationEffect(
                kind="drop_duplicates",
                rows_before=4,
                rows_after=3,
                columns_before=("region", "score"),
                columns_after=("region", "score"),
            ),
        ),
    )


def _versions(
    *,
    active: str = DATASET_ID,
    complete: bool = True,
    include_derived: bool = False,
) -> DatasetVersions:
    entries = [
        DatasetVersion(
            dataset_id=DATASET_ID,
            parent_dataset_id=None,
            plan_hash=None,
            operation_id=None,
            created_at="2026-12-13T12:00:00+00:00",
            is_source=True,
        )
    ]
    if include_derived:
        entries.append(
            DatasetVersion(
                dataset_id=DERIVED_ID,
                parent_dataset_id=DATASET_ID,
                plan_hash=PLAN_HASH,
                operation_id=OPERATION_ID,
                created_at="2026-12-13T12:30:00+00:00",
                is_source=False,
            )
        )
    return DatasetVersions(
        dataset_id=active, complete=complete, versions=tuple(entries)
    )


class _FakeClient:
    """Records calls and returns configured responses or raises configured errors."""

    def __init__(self) -> None:
        self.quality_calls: list[str] = []
        self.schema_calls: list[str] = []
        self.preview_calls: list[tuple[str, dict[str, Any], int]] = []
        self.apply_calls: list[tuple[str, str, dict[str, Any]]] = []
        self.metadata_calls: list[str] = []
        self.versions_calls: list[str] = []
        self.proposal_calls: list[tuple[str, str, dict[str, Any] | None]] = []
        self.closed = False

        self.quality_error: FrontendError | None = None
        self.apply_error: FrontendError | None = None
        self.metadata_error: FrontendError | None = None
        self.versions_error: FrontendError | None = None
        self.apply_result = _apply_result(created=True)
        self.versions_result = _versions()
        self.proposal_result = PreparationProposal(
            status="planned",
            plan={
                "version": 1,
                "operations": [{"kind": "drop_duplicates", "columns": None}],
            },
        )
        self.proposal_error: FrontendError | None = None
        self.validation_results: list[bool] = []
        self.validation_calls: list[tuple[str, dict[str, Any]]] = []

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed = True

    def get_quality(self, dataset_id: str) -> QualityReport:
        self.quality_calls.append(dataset_id)
        if self.quality_error is not None:
            raise self.quality_error
        return _quality()

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        self.schema_calls.append(dataset_id)
        return _schema()

    def plan_preparation(
        self,
        dataset_id: str,
        question: str,
        *,
        current_plan: dict[str, Any] | None = None,
    ) -> PreparationProposal:
        self.proposal_calls.append((dataset_id, question, current_plan))
        if self.proposal_error is not None:
            raise self.proposal_error
        return self.proposal_result

    def preview_preparation(
        self, dataset_id: str, plan: dict[str, Any], *, limit: int
    ) -> PreparationPreview:
        self.preview_calls.append((dataset_id, plan, limit))
        return _preview()

    def apply_preparation(
        self, dataset_id: str, operation_id: str, plan: dict[str, Any]
    ) -> PreparationApplyResult:
        self.apply_calls.append((dataset_id, operation_id, plan))
        if self.apply_error is not None:
            raise self.apply_error
        return self.apply_result

    def get_dataset_metadata(self, dataset_id: str) -> DatasetMetadata:
        self.metadata_calls.append(dataset_id)
        if self.metadata_error is not None:
            raise self.metadata_error
        return _metadata(dataset_id)

    def get_versions(self, dataset_id: str) -> DatasetVersions:
        self.versions_calls.append(dataset_id)
        if self.versions_error is not None:
            raise self.versions_error
        return self.versions_result

    def validate_analysis_plan(
        self, dataset_id: str, plan: dict[str, Any]
    ) -> AnalysisPlanValidation:
        self.validation_calls.append((dataset_id, plan))
        index = len(self.validation_calls) - 1
        valid = self.validation_results[index] if index < len(self.validation_results) else True
        return AnalysisPlanValidation(dataset_id=dataset_id, valid=valid)


def _render(
    client: _FakeClient,
    monkeypatch: pytest.MonkeyPatch,
    *,
    plan: list[dict[str, Any]] | None = None,
    preview: dict[str, Any] | None = None,
) -> AppTest:
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    if plan is not None:
        app.session_state[state_module.PREPARE_PLAN] = plan
    if preview is not None:
        app.session_state[state_module.PREPARE_PREVIEW] = preview
    return app.run()


def _button(app: AppTest, label: str):
    return next(button for button in app.button if button.label == label)


def _widget(collection, key: str):
    return next(item for item in collection if item.key == key)


def _texts(elements) -> list[str]:
    return [element.value for element in elements]


# ---------------------------------------------------------------------------
# Page and quality panel
# ---------------------------------------------------------------------------


def test_page_requires_an_active_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    monkeypatch.setattr(view, "ApiClient", lambda: client)

    app = AppTest.from_string(SCRIPT).run()

    assert list(app.exception) == []
    assert app.title[0].value == "Prepare"
    assert any("No dataset is active" in info.value for info in app.info)
    assert client.quality_calls == []
    assert client.schema_calls == []


def test_quality_panel_renders_metrics_table_and_warnings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    assert list(app.exception) == []
    assert client.quality_calls == [DATASET_ID]
    assert client.closed is True

    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Rows"] == "4"
    assert metrics["Columns"] == "2"
    assert metrics["Missing cells"] == "1"
    assert metrics["Duplicate rows"] == "1"

    assert any("no values" in warning.value for warning in app.warning)
    # The per-column table is the first dataframe on the page.
    assert len(app.dataframe) >= 1


def test_quality_error_is_reported_and_the_page_continues(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.quality_error = FrontendError(ErrorKind.UNAVAILABLE)
    app = _render(client, monkeypatch)

    assert any("not reachable" in error.value for error in app.error)
    # The schema still loads, so the plan builder is usable.
    assert client.schema_calls == [DATASET_ID]
    assert _button(app, "Add operation") is not None


def test_quality_is_fetched_once_per_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    app.run()

    assert client.quality_calls == [DATASET_ID]


def test_refresh_refetches_quality(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    _button(app, "Refresh quality").click().run()

    assert client.quality_calls == [DATASET_ID, DATASET_ID]


# ---------------------------------------------------------------------------
# Plan building
# ---------------------------------------------------------------------------


def test_adding_an_operation_appends_it_to_the_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    _button(app, "Add operation").click().run()

    assert list(app.exception) == []
    assert app.session_state[state_module.PREPARE_PLAN] == [
        {"kind": "drop_duplicates", "columns": None}
    ]
    assert any(
        "Drop duplicate rows" in markdown.value for markdown in app.markdown
    )


def test_an_invalid_selection_is_refused_and_nothing_is_added(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    _widget(app.selectbox, "dp.prepare_add_kind").set_value("drop_columns").run()
    _button(app, "Add operation").click().run()

    assert app.session_state[state_module.PREPARE_PLAN] == []
    assert any("Select at least one" in error.value for error in app.error)


def test_the_operation_limit_disables_adding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    operations = [{"kind": "drop_duplicates", "columns": None}] * prepare.MAX_OPERATIONS
    app = _render(client, monkeypatch, plan=operations)

    assert _button(app, "Add operation").disabled is True
    assert any(
        f"{prepare.MAX_OPERATIONS} operations" in caption.value
        for caption in app.caption
    )


def test_operations_can_be_removed(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    app = _render(
        client,
        monkeypatch,
        plan=[
            {"kind": "drop_duplicates", "columns": None},
            {"kind": "drop_columns", "columns": ["score"]},
        ],
    )

    _button(app, "Remove").click().run()

    assert app.session_state[state_module.PREPARE_PLAN] == [
        {"kind": "drop_columns", "columns": ["score"]}
    ]


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


def test_preview_sends_the_plan_and_renders_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch, plan=list(PLAN["operations"]))
    assert client.preview_calls == []

    _button(app, "Preview plan").click().run()

    assert client.preview_calls == [(DATASET_ID, PLAN, 20)]
    stored = app.session_state[state_module.PREPARE_PREVIEW]
    assert stored["plan"] == PLAN

    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Rows before"] == "4"
    assert metrics["Rows after"] == "3"
    assert any("Showing the first 2" in caption.value for caption in app.caption)


def test_a_changed_plan_marks_the_preview_stale(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(
        client,
        monkeypatch,
        plan=[{"kind": "drop_columns", "columns": ["score"]}],
        preview={
            "dataset_id": DATASET_ID,
            "plan": PLAN,
            "preview": _preview(),
        },
    )

    assert any("changed since this preview" in warning.value for warning in app.warning)
    # Apply is not offered at all for a stale preview.
    assert any("changed since the last preview" in info.value for info in app.info)
    assert not any(button.label == "Apply plan" for button in app.button)


def test_preview_is_not_run_during_ordinary_reruns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch, plan=list(PLAN["operations"]))

    app.run()
    app.run()

    assert client.preview_calls == []


def test_ordinary_reruns_never_create_an_apply_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An identifier exists only once the user actually applies."""

    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)

    app.run()
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    assert app.session_state[state_module.PREPARE_ATTEMPT] is None
    assert client.apply_calls == []


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


def _ready_to_apply(client: _FakeClient, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    return _render(
        client,
        monkeypatch,
        plan=list(PLAN["operations"]),
        preview={"dataset_id": DATASET_ID, "plan": PLAN, "preview": _preview()},
    )


def test_apply_requires_confirmation(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)

    assert _button(app, "Apply plan").disabled is True

    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    assert _button(app, "Apply plan").disabled is False


def test_apply_201_reports_a_new_version_without_switching(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    _button(app, "Apply plan").click().run()

    assert len(client.apply_calls) == 1
    dataset_id, operation_id, plan = client.apply_calls[0]
    assert (dataset_id, plan) == (DATASET_ID, PLAN)
    assert len(operation_id) == 32

    assert any("new dataset version was created" in success.value for success in app.success)
    assert any(DERIVED_ID in code.value for code in app.code)
    # The active dataset is untouched until the user asks for it.
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID
    assert app.session_state[state_module.PREPARE_STATUS] == "applied"


def test_apply_200_reports_a_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    client.apply_result = _apply_result(created=False)
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    _button(app, "Apply plan").click().run()

    assert any(
        "already been completed" in success.value for success in app.success
    )
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID


def test_a_retry_reuses_the_operation_id(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _FakeClient()
    client.apply_error = FrontendError(ErrorKind.TIMEOUT)
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    _button(app, "Apply plan").click().run()
    assert app.session_state[state_module.PREPARE_STATUS] == "uncertain"

    client.apply_error = None
    _button(app, "Retry this apply").click().run()

    assert len(client.apply_calls) == 2
    assert client.apply_calls[0][1] == client.apply_calls[1][1]
    assert app.session_state[state_module.PREPARE_STATUS] == "applied"


def test_a_completed_apply_does_not_offer_apply_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    _button(app, "Apply plan").click().run()

    assert app.session_state[state_module.PREPARE_STATUS] == "applied"
    assert not any(button.label == "Apply plan" for button in app.button)
    assert any(
        "has been applied" in info.value for info in app.info
    )
    assert any(
        button.label == "Start a new preparation" for button in app.button
    )


def test_editing_the_plan_after_apply_keeps_the_result_visible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()

    _button(app, "Remove").click().run()

    assert list(app.exception) == []
    # The applied version stays reachable even though the plan moved on.
    assert any(DERIVED_ID in code.value for code in app.code)
    assert any(button.label == "Open this version" for button in app.button)
    # And the current, changed plan is not authorised by the old preview.
    assert not any(button.label == "Apply plan" for button in app.button)


def test_starting_a_new_preparation_keeps_the_last_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()

    _button(app, "Start a new preparation").click().run()

    assert app.session_state[state_module.PREPARE_STATUS] == "idle"
    assert app.session_state[state_module.PREPARE_ATTEMPT] is None
    assert any(DERIVED_ID in code.value for code in app.code)


def test_a_timeout_keeps_the_attempt_and_offers_no_new_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.apply_error = FrontendError(ErrorKind.TIMEOUT)
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    _button(app, "Apply plan").click().run()

    attempt = app.session_state[state_module.PREPARE_ATTEMPT]
    assert attempt is not None
    assert app.session_state[state_module.PREPARE_STATUS] == "uncertain"
    assert any("result is unknown" in warning.value for warning in app.warning)
    assert not any(button.label == "Start a new attempt" for button in app.button)

    # Retrying keeps the identifier, so a duplicate version is impossible.
    _button(app, "Retry this apply").click().run()
    assert client.apply_calls[0][1] == client.apply_calls[1][1]


def test_an_uncertain_apply_blocks_a_changed_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.apply_error = FrontendError(ErrorKind.TIMEOUT)
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()

    # A changed plan must not start a second operation while the first outcome
    # is unknown.
    _button(app, "Remove").click().run()

    assert app.session_state[state_module.PREPARE_STATUS] == "uncertain"
    assert not any(button.label == "Apply plan" for button in app.button)
    assert any(button.label == "Retry this apply" for button in app.button)
    assert len(client.apply_calls) == 1


def test_retrying_uses_the_stored_plan_when_the_current_plan_changed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.apply_error = FrontendError(ErrorKind.TIMEOUT)
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()

    _button(app, "Remove").click().run()
    client.apply_error = None
    _button(app, "Retry this apply").click().run()

    assert len(client.apply_calls) == 2
    assert client.apply_calls[1][2] == PLAN
    assert client.apply_calls[0][1] == client.apply_calls[1][1]


def test_switching_datasets_clears_the_previous_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()
    assert app.session_state[state_module.PREPARE_STATUS] == "applied"

    other = "e" * 32
    state_module.set_active_dataset(
        other, _metadata(other), app.session_state
    )
    app.run()

    assert list(app.exception) == []
    assert app.session_state[state_module.PREPARE_PLAN] == []
    assert app.session_state[state_module.PREPARE_RESULT] is None
    assert app.session_state[state_module.PREPARE_STATUS] == "idle"
    assert not any(DERIVED_ID in code.value for code in app.code)
    assert not any(button.label == "Open this version" for button in app.button)


def test_switching_datasets_clears_an_uncertain_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.apply_error = FrontendError(ErrorKind.TIMEOUT)
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()
    assert app.session_state[state_module.PREPARE_STATUS] == "uncertain"

    other = "e" * 32
    state_module.set_active_dataset(
        other, _metadata(other), app.session_state
    )
    app.run()

    assert app.session_state[state_module.PREPARE_STATUS] == "idle"
    assert app.session_state[state_module.PREPARE_ATTEMPT] is None
    assert not any(button.label == "Retry this apply" for button in app.button)


def test_a_conflict_offers_an_explicit_new_attempt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.apply_error = FrontendError(
        ErrorKind.HTTP, status_code=409, code="preparation_conflict"
    )
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()

    _button(app, "Apply plan").click().run()

    assert app.session_state[state_module.PREPARE_STATUS] == "conflict"
    assert any("conflicts with an earlier apply" in error.value for error in app.error)

    _button(app, "Start a new attempt").click().run()

    assert app.session_state[state_module.PREPARE_ATTEMPT] is None
    assert app.session_state[state_module.PREPARE_STATUS] == "idle"


def test_open_this_version_switches_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _ready_to_apply(client, monkeypatch)
    _widget(app.checkbox, "dp.prepare_confirm_box").check().run()
    _button(app, "Apply plan").click().run()

    _button(app, "Open this version").click().run()

    assert client.metadata_calls == [DERIVED_ID]
    assert app.session_state[state_module.DATASET_ID] == DERIVED_ID
    assert app.session_state[state_module.PREPARE_PLAN] == []


def test_a_text_in_filter_keeps_exact_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    _widget(app.selectbox, "dp.prepare_add_kind").set_value("filter_rows").run()
    _widget(app.selectbox, "dp.add.filter").set_value("region").run()
    _widget(app.selectbox, "dp.add.operator.region").set_value("in").run()
    _widget(app.text_area, "dp.add.values.region").set_value(
        ' north\nnorth \nnorth\n""'
    ).run()
    _button(app, "Add operation").click().run()

    assert app.session_state[state_module.PREPARE_PLAN] == [
        {
            "kind": "filter_rows",
            "column": "region",
            "operator": "in",
            "values": [" north", "north ", "north", ""],
        }
    ]


# ---------------------------------------------------------------------------
# Version history
# ---------------------------------------------------------------------------


def _render_versions_view(
    client: _FakeClient,
    monkeypatch: pytest.MonkeyPatch,
    *,
    active: str = DATASET_ID,
    versions: DatasetVersions | None = None,
    plan: list[dict[str, Any]] | None = None,
) -> AppTest:
    client.versions_result = versions or _versions(active=active)
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = active
    app.session_state[state_module.DATASET_METADATA] = _metadata(active)
    if plan is not None:
        app.session_state[state_module.PREPARE_PLAN] = plan
    return app.run()


def _version_table(app: AppTest):
    return next(
        table.value
        for table in app.dataframe
        if "Version" in table.value.columns and "Status" in table.value.columns
    )


def test_version_history_marks_the_active_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(client, monkeypatch)

    table = _version_table(app)
    assert table["Version"].tolist() == ["Original dataset"]
    assert table["Status"].tolist() == ["Active"]
    assert any(
        f"Active version: {DATASET_ID}" in caption.value for caption in app.caption
    )
    assert client.versions_calls == [DATASET_ID]


def test_version_history_lists_derived_versions_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(
        client,
        monkeypatch,
        versions=_versions(active=DATASET_ID, include_derived=True),
    )

    table = _version_table(app)
    assert table["Version"].tolist() == ["Original dataset", "Derived"]
    assert table["Status"].tolist() == ["Active", "—"]
    assert table["Plan"].tolist() == ["—", f"{PLAN_HASH[:12]}…"]
    assert table["Operation"].tolist() == ["—", f"{OPERATION_ID[:8]}…"]


def test_the_active_derived_version_is_marked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(
        client,
        monkeypatch,
        active=DERIVED_ID,
        versions=_versions(active=DERIVED_ID, include_derived=True),
    )

    table = _version_table(app)
    assert table["Status"].tolist() == ["—", "Active"]


def test_an_incomplete_history_is_explained_without_inventing_a_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    orphan = DatasetVersions(
        dataset_id=DERIVED_ID,
        complete=False,
        versions=(
            DatasetVersion(
                dataset_id=DERIVED_ID,
                parent_dataset_id=None,
                plan_hash=PLAN_HASH,
                operation_id=OPERATION_ID,
                created_at="2026-12-13T12:30:00+00:00",
                is_source=False,
            ),
        ),
    )
    app = _render_versions_view(
        client, monkeypatch, active=DERIVED_ID, versions=orphan
    )

    assert any("incomplete" in warning.value for warning in app.warning)
    assert not any(
        button.label == "Open the original dataset" for button in app.button
    )
    assert any(
        "original dataset is not part of this history" in caption.value
        for caption in app.caption
    )


def test_version_history_failure_is_actionable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.versions_error = FrontendError(
        ErrorKind.HTTP, status_code=404, code="dataset_not_found"
    )
    app = _render_versions_view(client, monkeypatch)

    assert list(app.exception) == []
    assert any("no longer available" in error.value for error in app.error)
    assert any(
        "could not be loaded" in caption.value for caption in app.caption
    )
    assert not any(
        "Version" in table.value.columns for table in app.dataframe
    )


def test_switching_to_a_version_activates_it_and_clears_preparation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(
        client,
        monkeypatch,
        versions=_versions(active=DATASET_ID, include_derived=True),
        plan=[{"kind": "drop_duplicates", "columns": None}],
    )

    _widget(app.selectbox, "dp.prepare_version_choice").set_value(DERIVED_ID).run()
    _button(app, "Open selected version").click().run()

    assert client.metadata_calls == [DERIVED_ID]
    assert app.session_state[state_module.DATASET_ID] == DERIVED_ID
    assert app.session_state[state_module.PREPARE_PLAN] == []
    assert app.session_state[state_module.PREPARE_STATUS] == "idle"


def test_a_failed_switch_keeps_the_active_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(
        client,
        monkeypatch,
        versions=_versions(active=DATASET_ID, include_derived=True),
    )
    client.metadata_error = FrontendError(
        ErrorKind.HTTP, status_code=404, code="dataset_not_found"
    )

    _widget(app.selectbox, "dp.prepare_version_choice").set_value(DERIVED_ID).run()
    _button(app, "Open selected version").click().run()

    assert app.session_state[state_module.DATASET_ID] == DATASET_ID
    assert any("no longer available" in error.value for error in app.error)
    assert any("was not changed" in caption.value for caption in app.caption)


def test_returning_to_the_source_uses_the_source_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(
        client,
        monkeypatch,
        active=DERIVED_ID,
        versions=_versions(active=DERIVED_ID, include_derived=True),
    )

    _button(app, "Open the original dataset").click().run()

    assert client.metadata_calls == [DATASET_ID]
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID


def test_no_return_action_is_offered_on_the_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(client, monkeypatch)

    assert not any(
        button.label == "Open the original dataset" for button in app.button
    )


def test_version_history_is_fetched_once_per_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render_versions_view(client, monkeypatch)

    app.run()

    assert client.versions_calls == [DATASET_ID]


def test_a_stale_version_choice_is_ignored(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    app.session_state[state_module.PREPARE_VERSION_CHOICE] = "f" * 32
    app.run()

    assert list(app.exception) == []
    assert _widget(app.selectbox, "dp.prepare_version_choice").value == DATASET_ID


def _render_with_sample(
    client: _FakeClient,
    monkeypatch: pytest.MonkeyPatch,
) -> AppTest:
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    client.versions_result = _versions(active=DATASET_ID, include_derived=True)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    state_module.set_sample_lineage(DATASET_ID, "retail_sales", app.session_state)
    state_module.set_sample_lineage(DERIVED_ID, "retail_sales", app.session_state)
    state_module.set_active_sample("retail_sales", DATASET_ID, app.session_state)
    return app.run()


def _open_derived(app: AppTest) -> AppTest:
    _widget(app.selectbox, "dp.prepare_version_choice").set_value(DERIVED_ID).run()
    return _button(app, "Open selected version").click().run()


def test_opening_a_derived_version_keeps_valid_sample_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.validation_results = [True] * 6
    app = _open_derived(_render_with_sample(client, monkeypatch))

    assert list(app.exception) == []
    assert app.session_state[state_module.DATASET_ID] == DERIVED_ID
    assert state_module.active_sample_id(DERIVED_ID, app.session_state) == "retail_sales"
    guidance = state_module.sample_guidance(DERIVED_ID, app.session_state)
    assert guidance is not None
    assert len(guidance["question_texts"]) == 6
    assert all(dataset_id == DERIVED_ID for dataset_id, _plan in client.validation_calls)


def test_opening_a_derived_version_clears_invalid_sample_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.validation_results = [False] * 6
    app = _open_derived(_render_with_sample(client, monkeypatch))

    assert list(app.exception) == []
    assert app.session_state[state_module.DATASET_ID] == DERIVED_ID
    assert state_module.active_sample_id(DERIVED_ID, app.session_state) is None
    guidance = state_module.sample_guidance(DERIVED_ID, app.session_state)
    assert guidance is not None
    assert guidance["question_texts"] == []
    assert "cleared" in (guidance["notice"] or "")


def test_returning_to_original_restores_valid_sample_guidance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.validation_results = [False] * 6
    app = _open_derived(_render_with_sample(client, monkeypatch))

    app = _button(app, "Open the original dataset").click().run()

    assert list(app.exception) == []
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID
    assert state_module.active_sample_id(DATASET_ID, app.session_state) == "retail_sales"
    guidance = state_module.sample_guidance(DATASET_ID, app.session_state)
    assert guidance is not None
    assert len(guidance["question_texts"]) == 6


def test_apply_propagates_verified_sample_lineage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    script = (
        "from frontend.state import (\n"
        "    initialize_state, set_active_dataset, set_sample_lineage,\n"
        ")\n"
        "initialize_state()\n"
        f"set_active_dataset('{DATASET_ID}', None)\n"
        f"set_sample_lineage('{DATASET_ID}', 'retail_sales')\n"
        "from frontend.views import prepare\n"
        f"prepare._run_apply('{DATASET_ID}', '{OPERATION_ID}', {{}})\n"
    )

    app = AppTest.from_string(script).run()

    assert list(app.exception) == []
    assert state_module.sample_id_for_lineage(DERIVED_ID, app.session_state) == (
        "retail_sales"
    )
    assert state_module.sample_id_for_lineage(DATASET_ID, app.session_state) == (
        "retail_sales"
    )


def test_sample_named_dataset_without_lineage_is_not_tagged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.versions_result = _versions(active=DATASET_ID, include_derived=True)
    original_get_metadata = client.get_dataset_metadata

    def sample_named_metadata(dataset_id: str):
        return replace(original_get_metadata(dataset_id), filename="retail_sales.csv")

    client.get_dataset_metadata = sample_named_metadata
    monkeypatch.setattr(view, "ApiClient", lambda: client)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    app.run()

    app = _open_derived(app)

    assert list(app.exception) == []
    assert state_module.active_sample_id(DERIVED_ID, app.session_state) is None
    assert state_module.sample_guidance(DERIVED_ID, app.session_state) is None
    assert client.validation_calls == []


# ---------------------------------------------------------------------------
# AI preparation proposals and operation editing
# ---------------------------------------------------------------------------


def _propose(app, question: str, label: str = "Propose plan with AI"):
    app = _widget(app.text_area, view._AI_QUESTION_KEY).set_value(question).run()
    return _button(app, label).click().run()


def test_ai_proposal_is_displayed_without_preview_or_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(client, monkeypatch)

    app = _propose(app, "Remove duplicate rows")

    assert list(app.exception) == []
    assert len(client.proposal_calls) == 1
    assert client.proposal_calls[0] == (
        DATASET_ID,
        "Remove duplicate rows",
        None,
    )
    assert any(
        "Drop duplicate rows" in item.value for item in app.markdown
    )
    assert app.session_state[state_module.PREPARE_PLAN] == []
    assert client.preview_calls == []
    assert client.apply_calls == []
    assert app.session_state[state_module.PREPARE_STATUS] == "idle"


def test_using_an_ai_proposal_only_edits_the_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _propose(_render(client, monkeypatch), "Remove duplicate rows")

    _button(app, "Use proposal in plan").click().run()

    assert app.session_state[state_module.PREPARE_PLAN] == [
        {"kind": "drop_duplicates", "columns": None}
    ]
    assert client.preview_calls == []
    assert client.apply_calls == []
    assert app.session_state[state_module.PREPARE_STATUS] == "idle"


def test_refining_sends_the_current_plan_and_preserves_it_until_adopted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    draft = [{"kind": "drop_missing", "how": "any", "columns": None}]
    app = _render(client, monkeypatch, plan=draft)

    app = _propose(app, "Also trim text", "Refine current plan")

    assert list(app.exception) == []
    sent = client.proposal_calls[0][2]
    assert sent is not None
    assert sent["operations"][0]["kind"] == "drop_missing"
    assert app.session_state[state_module.PREPARE_PLAN] == draft
    assert client.apply_calls == []


def test_unsupported_ai_proposal_does_not_change_the_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    client.proposal_result = PreparationProposal(
        status="unsupported", reason_code="ambiguous_question"
    )
    app = _render(client, monkeypatch, plan=[{"kind": "drop_duplicates"}])

    app = _propose(app, "Make it cleaner")

    assert app.session_state[state_module.PREPARE_PLAN] == [
        {"kind": "drop_duplicates"}
    ]
    assert any("ambiguous" in item.value.lower() for item in app.warning)
    assert client.preview_calls == []
    assert client.apply_calls == []


def test_existing_operation_parameters_can_be_edited(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(
        client,
        monkeypatch,
        plan=[{"kind": "drop_duplicates", "columns": ["region"]}],
    )

    _button(app, "Edit").click().run()
    _widget(app.multiselect, "dp.prepare_edit.0.dup").set_value(["score"]).run()
    app = _button(app, "Save changes").click().run()

    assert list(app.exception) == []
    assert app.session_state[state_module.PREPARE_PLAN] == [
        {"kind": "drop_duplicates", "columns": ["score"]}
    ]
    assert client.preview_calls == []
    assert client.apply_calls == []


def test_opening_an_edit_form_ignores_stale_widget_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    app = _render(
        client,
        monkeypatch,
        plan=[{"kind": "drop_duplicates", "columns": ["region"]}],
    )
    app.session_state["dp.prepare_edit.0.dup"] = ["stale"]

    app = _button(app, "Edit").click().run()

    assert _widget(app.multiselect, "dp.prepare_edit.0.dup").value == ["region"]
