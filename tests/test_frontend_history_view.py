"""History page: listing, selection, isolation, and clearing."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import (
    AskAnalysis,
    AskAnswer,
    AskExplanation,
    DatasetColumn,
    DatasetMetadata,
)
from frontend.history import create_entry

SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import history\n"
    "history.render()\n"
)

DATASET_ID = "a" * 32
OTHER_ID = "b" * 32


def _answer(
    text: str = "The dataset contains 2 rows.",
    rows: tuple[dict[str, Any], ...] = ({"row_count": 2},),
    *,
    operation: str = "count_rows",
    group_by: tuple[str, ...] = (),
) -> AskAnswer:
    return AskAnswer(
        status="answered",
        analysis=AskAnalysis(
            operation=operation,
            columns_used=(),
            group_by=group_by,
            filters_applied=(),
            source_row_count=2,
            matched_row_count=2,
            result_row_count=len(rows),
            rows=rows,
            truncated=False,
            row_limit=100,
            evidence=("Computed by the analysis engine.",),
            limitations=(),
        ),
        explanation=AskExplanation(text=text, source="ai_assisted", verified=True),
    )


def _entry(
    question: str = "how many rows?",
    *,
    dataset_id: str = DATASET_ID,
    filename: str = "sales.csv",
    answer: AskAnswer | None = None,
    hour: int = 15,
):
    return create_entry(
        dataset_id=dataset_id,
        dataset_filename=filename,
        question=question,
        answer=answer or _answer(),
        now=datetime(2026, 12, 12, hour, 0, tzinfo=timezone.utc),
    )


def _metadata(dataset_id: str = DATASET_ID, filename: str = "sales.csv"):
    return DatasetMetadata(
        dataset_id=dataset_id,
        filename=filename,
        file_type="csv",
        row_count=2,
        column_count=2,
        columns=(
            DatasetColumn(name="region", data_type="object"),
            DatasetColumn(name="amount", data_type="float64"),
        ),
        created_at="2026-12-12T14:00:00+00:00",
        expires_at="2026-12-12T15:00:00+00:00",
    )


def _render(
    entries: object,
    *,
    active_id: str | None = None,
    last_answer: object = None,
) -> AppTest:
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.ANALYSIS_HISTORY] = entries
    if active_id is not None:
        app.session_state[state_module.DATASET_ID] = active_id
        app.session_state[state_module.DATASET_METADATA] = _metadata(active_id)
    app.session_state[state_module.LAST_ANSWER] = last_answer
    return app.run()


def _captions(app: AppTest) -> str:
    return " ".join(caption.value for caption in app.caption)


# ---------------------------------------------------------------------------
# Empty and malformed state
# ---------------------------------------------------------------------------


def test_empty_history_explains_what_is_recorded() -> None:
    app = _render([])

    assert list(app.exception) == []
    message = " ".join(info.value for info in app.info)
    assert "No analyses have been recorded" in message
    assert "AI Analyst (/ask) results" in message
    assert "deterministic demo runs are not" in message
    assert len(app.selectbox) == 0
    assert len(app.dataframe) == 0


def test_malformed_history_is_ignored_without_crashing() -> None:
    app = _render([{"question": "q"}, "nonsense", 7])

    assert list(app.exception) == []
    assert any("No analyses have been recorded" in info.value for info in app.info)
    assert any("could not be read" in warning.value for warning in app.warning)
    assert len(app.dataframe) == 0


def test_a_non_list_history_is_treated_as_empty() -> None:
    app = _render("not a list")

    assert list(app.exception) == []
    assert any("No analyses have been recorded" in info.value for info in app.info)


# ---------------------------------------------------------------------------
# Listing and selection
# ---------------------------------------------------------------------------


def test_entries_are_listed_newest_first() -> None:
    newest = _entry("newest question", hour=16)
    older = _entry("older question", hour=15)

    app = _render([newest, older])

    options = list(app.selectbox[0].options)
    assert len(options) == 2
    assert "newest question" in options[0]
    assert "older question" in options[1]
    assert "sales.csv" in options[0]


def test_the_newest_entry_is_selected_by_default() -> None:
    newest = _entry("newest question", hour=16)
    older = _entry("older question", hour=15)

    app = _render([newest, older])

    assert app.selectbox[0].value == newest.entry_id


def test_selecting_an_entry_renders_its_result() -> None:
    entry = _entry(answer=_answer("There are 2 rows in total."))

    app = _render([entry])

    assert list(app.exception) == []
    assert "Recorded analysis" in [item.value for item in app.subheader]
    assert any("2 rows in total" in item.value for item in app.markdown)
    assert len(app.dataframe) == 1


def test_a_remembered_selection_is_restored() -> None:
    newest = _entry("newest question", hour=16)
    older = _entry("older question", hour=15)
    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.ANALYSIS_HISTORY] = [newest, older]
    app.session_state[state_module.HISTORY_SELECTION] = older.entry_id
    app.run()

    assert app.selectbox[0].value == older.entry_id
    assert "older question" in _captions(app)


def test_a_historical_result_is_labelled_as_recorded() -> None:
    app = _render([_entry()])

    infos = " ".join(item.value for item in app.info)
    assert "Historical result" in infos
    assert "does not run the analysis again" in infos


def test_history_survives_a_rerun() -> None:
    app = _render([_entry("first"), _entry("second")])

    app.run()

    assert list(app.exception) == []
    assert len(app.selectbox[0].options) == 2
    assert len(app.dataframe) == 1


# ---------------------------------------------------------------------------
# Dataset context and isolation
# ---------------------------------------------------------------------------


def test_an_entry_from_the_active_dataset_is_marked_active() -> None:
    app = _render([_entry()], active_id=DATASET_ID)

    assert "(active)" in _captions(app)
    assert list(app.warning) == []


def test_an_entry_from_another_dataset_is_marked_and_explained() -> None:
    app = _render([_entry()], active_id=OTHER_ID)

    warnings = " ".join(item.value for item in app.warning)
    assert "not the active dataset" in warnings
    assert "nothing is re-run" in warnings
    # Selecting a record never switches the workspace to its dataset.
    assert app.session_state[state_module.DATASET_ID] == OTHER_ID
    assert app.session_state[state_module.DATASET_METADATA].dataset_id == OTHER_ID


def test_an_entry_from_a_deleted_dataset_still_renders() -> None:
    app = _render([_entry()], active_id=None)

    assert list(app.exception) == []
    assert len(app.dataframe) == 1
    assert "not the active dataset" in " ".join(
        item.value for item in app.warning
    )


def test_visiting_history_does_not_overwrite_the_live_answer() -> None:
    live = {"dataset_id": OTHER_ID, "question": "live", "answer": _answer("live")}

    app = _render([_entry()], active_id=OTHER_ID, last_answer=live)

    assert app.session_state[state_module.LAST_ANSWER] is live


def test_a_historical_grouped_result_still_draws_a_chart() -> None:
    answer = _answer(
        "Grouped.",
        (
            {"region": "north", "sum_amount": 10.0},
            {"region": "south", "sum_amount": 4.0},
        ),
        operation="group_by",
        group_by=("region",),
    )

    app = _render([_entry(answer=answer)])

    assert len(app.get("vega_lite_chart")) == 1


# ---------------------------------------------------------------------------
# Clearing
# ---------------------------------------------------------------------------


def test_clearing_requires_confirmation() -> None:
    app = _render([_entry()])

    assert app.button[0].disabled is True

    app.checkbox[0].check().run()

    assert app.button[0].disabled is False


def test_clearing_empties_the_history() -> None:
    app = _render([_entry("first"), _entry("second")])
    app.checkbox[0].check().run()

    app.button[0].click().run()

    assert list(app.exception) == []
    assert app.session_state[state_module.ANALYSIS_HISTORY] == []
    assert app.session_state[state_module.HISTORY_SELECTION] is None
    assert any("No analyses have been recorded" in info.value for info in app.info)


def test_clearing_resets_the_confirmation_for_later_visits() -> None:
    app = _render([_entry()])
    app.checkbox[0].check().run()
    app.button[0].click().run()

    app.session_state[state_module.ANALYSIS_HISTORY] = [_entry("new one")]
    app.run()

    assert app.checkbox[0].value is False
    assert app.button[0].disabled is True
