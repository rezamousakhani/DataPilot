"""In-session analysis history.

A history entry is a self-contained record of one *answered* analysis: the
question, the dataset it was asked of, when it was asked, and the exact
answered envelope the backend returned. Revisiting an entry renders that stored
envelope — it never re-runs planning, execution, or explanation, and it never
touches the active dataset.

Two properties are load-bearing:

* **History is immutable.** Entries are frozen, and the stored answer is a deep
  copy, so a later request cannot mutate an earlier record.
* **History is untrusted input.** Session state can be stale, hand-edited, or
  left over from an older build, so every entry is validated on read and
  malformed ones are ignored rather than rendered.

Nothing here is persisted: the list lives in Streamlit session state and
disappears with the browser session. No credential, provider request, or stack
trace is ever stored.
"""

from __future__ import annotations

import copy
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone

from frontend.api_client import AskAnswer

#: Newest entries are kept; older ones fall off the end. The cap bounds session
#: memory, because one entry can hold up to 1000 result rows.
MAX_HISTORY_ENTRIES = 20


@dataclass(frozen=True, slots=True)
class HistoryEntry:
    """One recorded analysis. Everything needed to re-render it is here."""

    entry_id: str
    dataset_id: str
    dataset_filename: str
    question: str
    asked_at: datetime
    answer: AskAnswer

    @property
    def status(self) -> str:
        """The recorded envelope status; history only holds answered analyses."""

        return self.answer.status


def _sound(entry: object) -> bool:
    """True when a stored object is a complete, renderable history entry."""

    if not isinstance(entry, HistoryEntry):
        return False
    if not isinstance(entry.entry_id, str) or not entry.entry_id:
        return False
    if not isinstance(entry.dataset_id, str) or not entry.dataset_id:
        return False
    if not isinstance(entry.dataset_filename, str):
        return False
    if not isinstance(entry.question, str) or not entry.question.strip():
        return False
    if not isinstance(entry.asked_at, datetime):
        return False
    if not isinstance(entry.answer, AskAnswer) or not entry.answer.answered:
        return False
    return True


def valid_entries(raw: object) -> tuple[HistoryEntry, ...]:
    """Return only the sound entries, in stored order, without duplicates.

    A non-list value, a foreign object, or a malformed entry is ignored: a
    corrupt session must not take the History page down.
    """

    if not isinstance(raw, (list, tuple)):
        return ()
    entries: list[HistoryEntry] = []
    seen: set[str] = set()
    for item in raw:
        if not _sound(item) or item.entry_id in seen:
            continue
        seen.add(item.entry_id)
        entries.append(item)
    return tuple(entries)


def create_entry(
    *,
    dataset_id: str,
    dataset_filename: str,
    question: str,
    answer: AskAnswer,
    now: datetime | None = None,
) -> HistoryEntry:
    """Build one entry for an answered analysis.

    Raises ``ValueError`` for a refusal or a blank question: history records
    results, so an unsupported outcome is never presented as one.
    """

    if not isinstance(answer, AskAnswer) or not answer.answered:
        raise ValueError("only an answered analysis can be recorded")
    if not isinstance(dataset_id, str) or not dataset_id:
        raise ValueError("dataset_id must be a non-empty string")
    if not isinstance(dataset_filename, str):
        raise ValueError("dataset_filename must be a string")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be a non-empty string")

    return HistoryEntry(
        entry_id=uuid.uuid4().hex,
        dataset_id=dataset_id,
        dataset_filename=dataset_filename,
        question=question.strip(),
        asked_at=now if now is not None else datetime.now(timezone.utc),
        # The stored answer must not share mutable row dictionaries with the
        # caller, so a later render cannot mutate an earlier record.
        answer=copy.deepcopy(answer),
    )


def append_entry(
    history: Sequence[HistoryEntry],
    entry: HistoryEntry,
    *,
    limit: int = MAX_HISTORY_ENTRIES,
) -> list[HistoryEntry]:
    """Return a new newest-first list with ``entry`` prepended.

    The input sequence is never modified, and an entry whose id is already
    present replaces the old copy instead of appearing twice.
    """

    if limit < 1:
        raise ValueError("limit must be positive")
    kept = [item for item in history if item.entry_id != entry.entry_id]
    return [entry, *kept][:limit]


def format_timestamp(entry: HistoryEntry) -> str:
    """Render the recorded time as a short UTC label."""

    asked_at = entry.asked_at
    if asked_at.tzinfo is None:
        asked_at = asked_at.replace(tzinfo=timezone.utc)
    return asked_at.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def entry_label(entry: HistoryEntry) -> str:
    """A one-line label for the entry selector, naming the dataset too."""

    question = entry.question
    if len(question) > 70:
        question = f"{question[:69]}…"
    return (
        f"{format_timestamp(entry)} · {entry.dataset_filename} · {question}"
    )


__all__ = [
    "MAX_HISTORY_ENTRIES",
    "HistoryEntry",
    "append_entry",
    "create_entry",
    "entry_label",
    "format_timestamp",
    "valid_entries",
]
