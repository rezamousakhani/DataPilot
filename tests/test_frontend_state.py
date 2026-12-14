"""Frontend session state: defaults, idempotence, explicit reset."""

from __future__ import annotations

from typing import Any

from frontend import state


def test_initial_state_contains_every_owned_key() -> None:
    store: dict[str, Any] = {}

    state.initialize_state(store)

    assert set(store) == set(state.DEFAULTS)
    assert store[state.DATASET_ID] is None
    assert store[state.ANALYSIS_HISTORY] == []


def test_initialization_is_idempotent_and_preserves_values() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    store[state.DATASET_ID] = "abc"

    state.initialize_state(store)

    assert store[state.DATASET_ID] == "abc"
    assert len(store) == len(state.DEFAULTS)


def test_default_mutable_values_are_not_shared_between_sessions() -> None:
    first: dict[str, Any] = {}
    second: dict[str, Any] = {}

    state.initialize_state(first)
    state.initialize_state(second)
    first[state.ANALYSIS_HISTORY].append({"question": "how many rows?"})

    assert second[state.ANALYSIS_HISTORY] == []


def test_reset_restores_defaults_and_drops_unknown_keys_untouched() -> None:
    store: dict[str, Any] = {"unrelated": "keep"}
    state.initialize_state(store)
    store[state.DATASET_ID] = "abc"
    store[state.ANALYSIS_HISTORY].append({"question": "q"})

    state.reset_state(store)

    assert store[state.DATASET_ID] is None
    assert store[state.ANALYSIS_HISTORY] == []
    assert store["unrelated"] == "keep"


def test_reset_returns_fresh_containers() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    history = store[state.ANALYSIS_HISTORY]
    history.append({"question": "q"})

    state.reset_state(store)

    assert store[state.ANALYSIS_HISTORY] == []
    assert store[state.ANALYSIS_HISTORY] is not history


def test_clear_active_dataset_keeps_history_and_last_answer() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    store[state.DATASET_ID] = "abc"
    store[state.DATASET_METADATA] = {"row_count": 3}
    store[state.DATASET_SCHEMA] = {"columns": []}
    store[state.DATASET_PREVIEW] = {"rows": []}
    store[state.ANALYSIS_HISTORY].append({"question": "q"})
    store[state.LAST_ANSWER] = {"status": "answered"}

    state.clear_active_dataset(store)

    assert store[state.DATASET_ID] is None
    assert store[state.DATASET_METADATA] is None
    assert store[state.DATASET_SCHEMA] is None
    assert store[state.DATASET_PREVIEW] is None
    assert store[state.ANALYSIS_HISTORY] == [{"question": "q"}]
    assert store[state.LAST_ANSWER] == {"status": "answered"}


def test_state_keys_are_namespaced() -> None:
    for key in state.DEFAULTS:
        assert key.startswith(state.STATE_PREFIX)


def test_set_active_dataset_records_metadata_and_clears_confirmation() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    store[state.CONFIRM_DELETE] = True

    state.set_active_dataset("abc", {"row_count": 3}, store)

    assert store[state.DATASET_ID] == "abc"
    assert store[state.DATASET_METADATA] == {"row_count": 3}
    assert store[state.CONFIRM_DELETE] is False


def test_cached_schema_is_scoped_to_its_dataset() -> None:
    class _Schema:
        dataset_id = "abc"

    store: dict[str, Any] = {state.DATASET_SCHEMA: _Schema()}

    assert state.cached_schema("abc", store) is store[state.DATASET_SCHEMA]
    assert state.cached_schema("def", store) is None


def test_cached_schema_is_none_before_a_dataset_is_known() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)

    assert state.cached_schema("abc", store) is None


def test_history_view_keys_reset_with_the_session() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    store[state.HISTORY_SELECTION] = "entry"
    store[state.HISTORY_CLEAR_NONCE] = 3

    state.reset_state(store)

    assert store[state.HISTORY_SELECTION] is None
    assert store[state.HISTORY_CLEAR_NONCE] == 0


def test_history_selection_is_not_cleared_with_the_dataset() -> None:
    """History survives a dataset switch, including the remembered selection."""

    assert state.HISTORY_SELECTION not in state.ACTIVE_DATASET_KEYS
    assert state.ANALYSIS_HISTORY not in state.ACTIVE_DATASET_KEYS


def test_switching_datasets_clears_every_dataset_scoped_key() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    store[state.DATASET_ID] = "a" * 32
    store[state.DATASET_METADATA] = {"filename": "a.csv"}
    store[state.DATASET_SCHEMA] = object()
    store[state.DATASET_PREVIEW] = {"rows": []}
    store[state.PREPARE_PLAN] = [{"kind": "drop_duplicates"}]
    store[state.PREPARE_PREVIEW] = {"dataset_id": "a" * 32}
    store[state.PREPARE_ATTEMPT] = object()
    store[state.PREPARE_STATUS] = "applied"
    store[state.PREPARE_RESULT] = object()
    store[state.PREPARE_ERROR] = "safe message"
    store[state.PREPARE_VERSIONS] = {"dataset_id": "a" * 32}

    state.set_active_dataset("b" * 32, {"filename": "b.csv"}, store)

    assert store[state.DATASET_ID] == "b" * 32
    assert store[state.DATASET_METADATA] == {"filename": "b.csv"}
    for key in (
        state.DATASET_SCHEMA,
        state.DATASET_PREVIEW,
        state.PREPARE_PLAN,
        state.PREPARE_PREVIEW,
        state.PREPARE_ATTEMPT,
        state.PREPARE_RESULT,
        state.PREPARE_ERROR,
        state.PREPARE_VERSIONS,
    ):
        assert store[key] == state.DEFAULTS[key], key
    assert store[state.PREPARE_STATUS] == "idle"


def test_setting_the_same_dataset_active_keeps_preparation_state() -> None:
    store: dict[str, Any] = {}
    state.initialize_state(store)
    store[state.DATASET_ID] = "a" * 32
    store[state.DATASET_METADATA] = {"filename": "a.csv"}
    store[state.PREPARE_PLAN] = [{"kind": "drop_duplicates"}]
    store[state.PREPARE_STATUS] = "uncertain"
    store[state.PREPARE_ATTEMPT] = object()

    state.set_active_dataset("a" * 32, {"filename": "a.csv"}, store)

    assert store[state.PREPARE_PLAN] == [{"kind": "drop_duplicates"}]
    assert store[state.PREPARE_STATUS] == "uncertain"
    assert store[state.PREPARE_ATTEMPT] is not None
