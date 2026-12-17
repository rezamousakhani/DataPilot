"""Bounded, dataset-scoped conversational context for the AI Analyst.

The store keeps at most a small number of recent completed question/answer
turns per dataset in process memory. It is deliberately independent of the
dataset store and of HTTP: routes pass the already-loaded dataset id, and the
store enforces every limit (TTL, turns, bytes, message size, conversations)
before any turn can reach a planning prompt.

Two properties are load-bearing:

* **Dataset scope.** Every entry is keyed by the exact dataset id. A derived
  version has its own id, so it never inherits its parent's conversation.
  Clearing or expiring an entry increments its epoch, which makes an in-flight
  request's append a no-op instead of resurrecting cleared context.
* **Privacy.** The assistant summary is deterministic. When aggregate sharing
  is disabled it contains no result rows, counts, or analytical output; when
  enabled it contains only a tiny bounded preview of verified aggregate rows.
  It never contains SQL, bound filter values, raw dataset rows, or paths.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from datapilot.ai.context import serialize_context
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import AnalysisResult
from datapilot.core.settings import Settings

#: Maximum verified aggregate result rows included in one assistant summary
#: when aggregate sharing is enabled.
MAX_CONTEXT_RESULT_ROWS = 3

#: Neutral assistant text stored when aggregate sharing is disabled. It
#: deliberately carries no counts, rows, plan structure, or result details.
WITHHELD_SUMMARY = (
    "Analysis completed; result details are withheld by the privacy setting."
)


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One completed conversation turn, bounded to the configured limits."""

    question: str
    assistant: str


@dataclass(frozen=True, slots=True)
class ConversationSnapshot:
    """An immutable view of one dataset's context plus its reset epoch."""

    dataset_id: str
    epoch: int
    turns: tuple[ConversationTurn, ...]


@dataclass(slots=True)
class _ConversationState:
    turns: list[ConversationTurn]
    epoch: int
    updated_at: float
    expires_at: float


def _require_positive_int(name: str, value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def bound_message(text: str, max_chars: int) -> str:
    """Return ``text`` unchanged when it fits, otherwise a deterministic cut."""

    if not isinstance(text, str):
        raise ValueError("message must be a string")
    limit = _require_positive_int("max_chars", max_chars)
    if len(text) <= limit:
        return text
    if limit == 1:
        return text[:1]
    return text[: limit - 1] + "…"


def _turn_payload(turns: Sequence[ConversationTurn]) -> dict[str, list[dict[str, str]]]:
    return {
        "turns": [
            {"question": turn.question, "assistant": turn.assistant}
            for turn in turns
        ]
    }


def conversation_bytes(turns: Sequence[ConversationTurn]) -> int:
    """UTF-8 byte length of the serialized conversation context."""

    return len(serialize_context(_turn_payload(turns)).encode("utf-8"))


def bound_turns(
    turns: Sequence[ConversationTurn] | None,
    *,
    max_turns: int,
    max_bytes: int,
    max_message_chars: int,
) -> tuple[ConversationTurn, ...]:
    """Normalize, truncate, and prune turns to every configured bound.

    The newest turns are kept; oldest turns are dropped deterministically until
    the serialized UTF-8 payload fits ``max_bytes``. A malformed input fails
    closed as an empty context rather than being sent to a provider.
    """

    turns_limit = _require_positive_int("max_turns", max_turns)
    byte_limit = _require_positive_int("max_bytes", max_bytes)
    message_limit = _require_positive_int(
        "max_message_chars", max_message_chars
    )
    if turns is None:
        return ()
    if isinstance(turns, (str, bytes, bytearray)) or not isinstance(
        turns, Sequence
    ):
        return ()

    normalized: list[ConversationTurn] = []
    for item in turns:
        if not isinstance(item, ConversationTurn):
            continue
        question = bound_message(item.question, message_limit)
        assistant = bound_message(item.assistant, message_limit)
        if not question.strip():
            continue
        normalized.append(ConversationTurn(question=question, assistant=assistant))

    kept = normalized[-turns_limit:]
    while kept and conversation_bytes(kept) > byte_limit:
        kept.pop(0)
    return tuple(kept)


def apply_sharing_policy(
    turns: Sequence[ConversationTurn] | None,
    *,
    share_aggregates: bool,
    max_message_chars: int,
) -> tuple[ConversationTurn, ...]:
    """Project stored turns through the current aggregate-sharing policy.

    The stored assistant summary is left untouched so re-enabling sharing can
    restore the previously permitted context. When sharing is disabled, every
    assistant summary is replaced with the neutral withheld sentence, while
    user questions remain intact for follow-up resolution. Malformed input
    fails closed as an empty context.
    """

    if not isinstance(share_aggregates, bool):
        raise ValueError("share_aggregates must be a boolean")
    message_limit = _require_positive_int(
        "max_message_chars", max_message_chars
    )
    if turns is None:
        return ()
    if isinstance(turns, (str, bytes, bytearray)) or not isinstance(
        turns, Sequence
    ):
        return ()
    withheld = bound_message(WITHHELD_SUMMARY, message_limit)
    projected: list[ConversationTurn] = []
    for item in turns:
        if not isinstance(item, ConversationTurn):
            continue
        if share_aggregates:
            projected.append(item)
        else:
            projected.append(
                ConversationTurn(question=item.question, assistant=withheld)
            )
    return tuple(projected)


def build_assistant_summary(
    result: AnalysisResult,
    *,
    share_aggregates: bool,
    max_chars: int,
) -> str:
    """Build the bounded deterministic summary stored for one completed turn.

    The summary never contains SQL, parameters, filter values, evidence prose,
    or dataset paths. With sharing disabled it is a fixed neutral sentence.
    With sharing enabled it contains plan metadata and at most a few verified
    aggregate rows, then degrades to fit ``max_chars``.
    """

    limit = _require_positive_int("max_chars", max_chars)
    if not isinstance(share_aggregates, bool):
        raise ValueError("share_aggregates must be a boolean")
    if not share_aggregates:
        return bound_message(WITHHELD_SUMMARY, limit)

    grouping = result.date_grouping
    base: dict[str, object] = {
        "operation": result.operation,
        "columns_used": list(result.columns_used),
        "group_by": list(result.group_by),
        "date_grouping": (
            None
            if grouping is None
            else {"column": grouping.column, "granularity": grouping.granularity}
        ),
        "filters": [
            {"column": item.column, "operator": item.operator}
            for item in result.filters_applied
        ],
        "result_row_count": result.result_row_count,
        "truncated": result.execution.truncated,
    }

    candidates: list[dict[str, object]] = []
    if result.rows:
        with_rows = dict(base)
        with_rows["rows"] = [
            dict(row) for row in result.rows[:MAX_CONTEXT_RESULT_ROWS]
        ]
        candidates.append(with_rows)
    candidates.append(base)
    minimal: dict[str, object] = {
        "operation": result.operation,
        "result_row_count": result.result_row_count,
        "truncated": result.execution.truncated,
    }
    candidates.append(minimal)

    for candidate in candidates:
        serialized = json.dumps(
            candidate,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
            default=str,
        )
        if len(serialized) <= limit:
            return serialized
    return bound_message(
        json.dumps(minimal, ensure_ascii=False, separators=(",", ":")),
        limit,
    )


class ConversationStore:
    """Thread-safe, bounded in-memory conversation context per dataset id."""

    def __init__(
        self,
        settings: Settings,
        *,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._ttl = float(settings.ai_context_ttl_seconds)
        self._max_turns = settings.ai_context_max_turns
        self._max_bytes = settings.ai_context_max_bytes
        self._max_message_chars = settings.ai_context_max_message_chars
        self._max_conversations = settings.ai_context_max_conversations
        self._clock = clock if clock is not None else time.monotonic
        self._lock = threading.RLock()
        self._states: dict[str, _ConversationState] = {}
        self._epoch = 0

    def _next_epoch(self) -> int:
        self._epoch += 1
        return self._epoch

    def _new_state(self, now: float) -> _ConversationState:
        return _ConversationState(
            turns=[],
            epoch=self._next_epoch(),
            updated_at=now,
            expires_at=now + self._ttl,
        )

    def _evict_expired_locked(self, now: float) -> None:
        expired = [
            dataset_id
            for dataset_id, state in self._states.items()
            if now >= state.expires_at
        ]
        for dataset_id in expired:
            del self._states[dataset_id]

    def _enforce_capacity_locked(self, keep: str) -> None:
        while len(self._states) > self._max_conversations:
            candidates = [
                (state.updated_at, dataset_id)
                for dataset_id, state in self._states.items()
                if dataset_id != keep
            ]
            if not candidates:
                candidates = [
                    (state.updated_at, dataset_id)
                    for dataset_id, state in self._states.items()
                ]
            _, oldest = min(candidates)
            del self._states[oldest]

    def snapshot(self, dataset_id: str) -> ConversationSnapshot:
        """Return the current bounded turns and reset epoch for a dataset.

        Creates an empty state when none exists so concurrent first requests
        share one epoch; expired states are discarded and get a fresh epoch.
        """

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            state = self._states.get(dataset_id)
            if state is None:
                state = self._new_state(now)
                self._states[dataset_id] = state
                self._enforce_capacity_locked(dataset_id)
            return ConversationSnapshot(
                dataset_id=dataset_id,
                epoch=state.epoch,
                turns=tuple(state.turns),
            )

    def turns(self, dataset_id: str) -> tuple[ConversationTurn, ...]:
        """Return current turns without creating state for an unknown dataset."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            state = self._states.get(dataset_id)
            if state is None:
                return ()
            return tuple(state.turns)

    def append_turn(
        self,
        dataset_id: str,
        expected_epoch: int,
        turn: ConversationTurn,
    ) -> bool:
        """Append one completed turn if the context was not reset meanwhile."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        if not isinstance(expected_epoch, int) or isinstance(expected_epoch, bool):
            raise ValueError("expected_epoch must be an integer")
        if not isinstance(turn, ConversationTurn):
            raise ValueError("turn must be a ConversationTurn")
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            state = self._states.get(dataset_id)
            if state is None or state.epoch != expected_epoch:
                return False
            bounded = bound_turns(
                [*state.turns, turn],
                max_turns=self._max_turns,
                max_bytes=self._max_bytes,
                max_message_chars=self._max_message_chars,
            )
            state.turns = list(bounded)
            state.updated_at = now
            state.expires_at = now + self._ttl
            return True

    def clear(self, dataset_id: str) -> bool:
        """Clear one dataset's turns without touching datasets or history."""

        if not isinstance(dataset_id, str) or not dataset_id:
            raise ValueError("dataset_id must be a non-empty string")
        now = self._clock()
        with self._lock:
            self._evict_expired_locked(now)
            state = self._states.get(dataset_id)
            if state is None:
                return False
            had_turns = bool(state.turns)
            state.turns = []
            state.epoch = self._next_epoch()
            state.updated_at = now
            state.expires_at = now + self._ttl
            return had_turns

    def discard(self, dataset_id: str) -> None:
        """Forget a dataset's context entirely (used when the dataset is deleted)."""

        if not isinstance(dataset_id, str) or not dataset_id:
            return
        with self._lock:
            self._states.pop(dataset_id, None)


__all__ = [
    "MAX_CONTEXT_RESULT_ROWS",
    "WITHHELD_SUMMARY",
    "ConversationSnapshot",
    "ConversationStore",
    "ConversationTurn",
    "apply_sharing_policy",
    "bound_message",
    "bound_turns",
    "build_assistant_summary",
    "conversation_bytes",
]
