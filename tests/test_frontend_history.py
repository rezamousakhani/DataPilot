"""Analysis history: creation, ordering, validation, and isolation."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pytest

from frontend.api_client import AskAnalysis, AskAnswer, AskExplanation
from frontend.history import (
    MAX_HISTORY_ENTRIES,
    HistoryEntry,
    append_entry,
    create_entry,
    entry_label,
    format_timestamp,
    valid_entries,
)

DATASET_ID = "a" * 32


def _answer(
    *,
    rows: tuple[dict[str, Any], ...] = ({"row_count": 2},),
    status: str = "answered",
) -> AskAnswer:
    if status != "answered":
        return AskAnswer(status=status, reason_code="ambiguous_question")
    return AskAnswer(
        status="answered",
        analysis=AskAnalysis(
            operation="count_rows",
            columns_used=(),
            group_by=(),
            filters_applied=(),
            source_row_count=2,
            matched_row_count=2,
            result_row_count=len(rows),
            rows=rows,
            truncated=False,
            row_limit=100,
            evidence=(),
            limitations=(),
        ),
        explanation=AskExplanation(
            text="The dataset contains 2 rows.",
            source="ai_assisted",
            verified=True,
        ),
    )


def _entry(
    question: str = "how many rows?",
    *,
    dataset_id: str = DATASET_ID,
    filename: str = "sales.csv",
    now: datetime | None = None,
    answer: AskAnswer | None = None,
) -> HistoryEntry:
    return create_entry(
        dataset_id=dataset_id,
        dataset_filename=filename,
        question=question,
        answer=answer or _answer(),
        now=now or datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc),
    )


# ---------------------------------------------------------------------------
# Creation
# ---------------------------------------------------------------------------


def test_an_entry_records_the_analysis_context() -> None:
    entry = _entry("  how many rows?  ")

    assert entry.dataset_id == DATASET_ID
    assert entry.dataset_filename == "sales.csv"
    assert entry.question == "how many rows?"
    assert entry.status == "answered"
    assert entry.asked_at == datetime(2026, 12, 12, 15, 0, tzinfo=timezone.utc)
    assert entry.answer.analysis.rows == ({"row_count": 2},)


def test_each_entry_gets_a_unique_identifier() -> None:
    first = _entry()
    second = _entry()

    assert first.entry_id
    assert first.entry_id != second.entry_id


def test_repeated_questions_create_separate_entries() -> None:
    first = _entry("how many rows?")
    second = _entry("how many rows?")

    assert first.entry_id != second.entry_id
    assert len(append_entry([first], second)) == 2


def test_an_unsupported_answer_cannot_be_recorded() -> None:
    with pytest.raises(ValueError):
        create_entry(
            dataset_id=DATASET_ID,
            dataset_filename="sales.csv",
            question="what does this mean?",
            answer=_answer(status="unsupported"),
        )


@pytest.mark.parametrize("question", ["", "   ", "\n\t"])
def test_a_blank_question_cannot_be_recorded(question: str) -> None:
    with pytest.raises(ValueError):
        create_entry(
            dataset_id=DATASET_ID,
            dataset_filename="sales.csv",
            question=question,
            answer=_answer(),
        )


def test_a_blank_dataset_identifier_cannot_be_recorded() -> None:
    with pytest.raises(ValueError):
        create_entry(
            dataset_id="",
            dataset_filename="sales.csv",
            question="q",
            answer=_answer(),
        )


def test_the_recorded_answer_is_a_copy() -> None:
    """A later mutation of the live answer must not rewrite history."""

    answer = _answer(rows=({"region": "north", "sum_amount": 1},))
    entry = _entry(answer=answer)

    answer.analysis.rows[0]["sum_amount"] = 999

    assert entry.answer.analysis.rows[0]["sum_amount"] == 1


def test_an_entry_carries_no_credential_fields() -> None:
    fields = set(HistoryEntry.__dataclass_fields__)

    assert fields == {
        "entry_id",
        "dataset_id",
        "dataset_filename",
        "question",
        "asked_at",
        "answer",
    }


# ---------------------------------------------------------------------------
# Ordering and bounds
# ---------------------------------------------------------------------------


def test_newest_entry_is_first() -> None:
    older = _entry("older")
    newer = _entry("newer")

    assert [item.question for item in append_entry([older], newer)] == [
        "newer",
        "older",
    ]


def test_appending_does_not_mutate_the_existing_list() -> None:
    older = _entry("older")
    existing = [older]

    append_entry(existing, _entry("newer"))

    assert existing == [older]


def test_history_is_capped_and_drops_the_oldest() -> None:
    entries = [_entry(f"q{index}") for index in range(3)]

    kept = append_entry(entries, _entry("newest"), limit=2)

    assert [item.question for item in kept] == ["newest", "q0"]


def test_an_entry_is_not_duplicated_by_its_identifier() -> None:
    entry = _entry()

    kept = append_entry([entry], entry)

    assert len(kept) == 1


def test_the_cap_is_a_positive_bound() -> None:
    assert MAX_HISTORY_ENTRIES >= 1
    with pytest.raises(ValueError):
        append_entry([], _entry(), limit=0)


# ---------------------------------------------------------------------------
# Reading untrusted session state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("raw", [None, {}, "history", 7])
def test_a_non_list_history_reads_as_empty(raw: object) -> None:
    assert valid_entries(raw) == ()


def test_malformed_items_are_ignored() -> None:
    good = _entry()

    entries = valid_entries(
        [{"question": "q"}, "nonsense", 7, None, good]
    )

    assert entries == (good,)


def test_an_entry_with_a_blank_identifier_is_ignored() -> None:
    broken = HistoryEntry(
        entry_id="",
        dataset_id=DATASET_ID,
        dataset_filename="sales.csv",
        question="q",
        asked_at=datetime.now(timezone.utc),
        answer=_answer(),
    )

    assert valid_entries([broken]) == ()


def test_an_entry_with_an_unsupported_answer_is_ignored() -> None:
    broken = HistoryEntry(
        entry_id="id",
        dataset_id=DATASET_ID,
        dataset_filename="sales.csv",
        question="q",
        asked_at=datetime.now(timezone.utc),
        answer=_answer(status="unsupported"),
    )

    assert valid_entries([broken]) == ()


def test_a_duplicated_identifier_keeps_the_first_entry() -> None:
    first = _entry("first")
    second = HistoryEntry(
        entry_id=first.entry_id,
        dataset_id=first.dataset_id,
        dataset_filename=first.dataset_filename,
        question="second",
        asked_at=first.asked_at,
        answer=first.answer,
    )

    assert valid_entries([first, second]) == (first,)


def test_stored_order_is_preserved() -> None:
    newest = _entry("newest")
    older = _entry("older")

    assert valid_entries([newest, older]) == (newest, older)


# ---------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------


def test_timestamp_is_rendered_in_utc() -> None:
    entry = _entry(now=datetime(2026, 12, 12, 9, 5, tzinfo=timezone.utc))

    assert format_timestamp(entry) == "2026-12-12 09:05 UTC"


def test_a_naive_timestamp_is_treated_as_utc() -> None:
    entry = _entry(now=datetime(2026, 12, 12, 9, 5))

    assert format_timestamp(entry) == "2026-12-12 09:05 UTC"


def test_the_label_names_the_dataset_and_the_question() -> None:
    label = entry_label(_entry("how many rows?", filename="sales.csv"))

    assert "2026-12-12 15:00 UTC" in label
    assert "sales.csv" in label
    assert "how many rows?" in label


def test_a_long_question_is_shortened_in_the_label() -> None:
    label = entry_label(_entry("q" * 200))

    assert len(label) < 130
    assert "…" in label
