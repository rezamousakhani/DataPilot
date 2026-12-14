"""HTTP and storage tests for applying preparation plans as new versions.

These tests exercise real persistence: they assert on the filesystem state of
the store, not on mocked return values.
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from datapilot.api.app import create_app
from datapilot.core.errors import DatasetStorageError, PreparationConflictError
from datapilot.core.settings import Settings
from datapilot.data.session_store import (
    DatasetSessionStore,
    PreparationOperationIndex,
    PreparationOperationRecord,
)
from datapilot.preparation import PreparationPlan, plan_hash

SALES = b"region,score,note\nnorth,10,ok\nsouth,20,ok\nnorth,10,\nsouth,30,ok\n"

PLAN = {"operations": [{"kind": "drop_columns", "columns": ["note"]}]}


def _app(tmp_path: Path, **overrides: object):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )
    return create_app(settings)


def _upload(client: TestClient, contents: bytes, name: str = "data.csv") -> str:
    uploaded = client.post("/datasets", files={"file": (name, contents, "text/csv")})
    assert uploaded.status_code == 201
    return uploaded.json()["dataset_id"]


def _apply(
    client: TestClient,
    dataset_id: str,
    plan: dict = PLAN,
    operation_id: str = "op-00000001",
):
    return client.post(
        f"/datasets/{dataset_id}/preparations/apply",
        json={"operation_id": operation_id, "plan": plan},
    )


def _sessions(tmp_path: Path) -> list[str]:
    root = tmp_path / "sessions"
    return sorted(path.name for path in root.iterdir() if path.is_dir())


# ---------------------------------------------------------------------------
# Creating a version
# ---------------------------------------------------------------------------


def test_apply_creates_a_new_dataset_version(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        before = _sessions(tmp_path)

        response = _apply(client, source_id)

        assert response.status_code == 201
        body = response.json()
        assert body["created"] is True
        assert body["parent_dataset_id"] == source_id
        assert body["dataset_id"] != source_id
        assert body["plan_hash"] == plan_hash(PreparationPlan.model_validate(PLAN))
        assert body["operation_id"] == "op-00000001"
        assert body["source"] == {"row_count": 4, "column_count": 3}
        assert body["result"] == {"row_count": 4, "column_count": 2}
        assert body["effects"][0]["kind"] == "drop_columns"
        assert _sessions(tmp_path) == sorted([*before, body["dataset_id"]])


def test_apply_leaves_the_source_dataset_untouched(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        preview_before = client.get(f"/datasets/{source_id}/preview?limit=100").json()
        metadata_before = client.get(f"/datasets/{source_id}").json()

        derived = _apply(client, source_id).json()["dataset_id"]

        assert client.get(f"/datasets/{source_id}").json() == metadata_before
        assert (
            client.get(f"/datasets/{source_id}/preview?limit=100").json()
            == preview_before
        )
        # The parent still exists and still holds its own columns.
        assert [column["name"] for column in metadata_before["columns"]] == [
            "region",
            "score",
            "note",
        ]
        assert derived != source_id


def test_derived_version_works_with_existing_endpoints(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        derived = _apply(client, source_id).json()["dataset_id"]

        assert client.get(f"/datasets/{derived}").status_code == 200
        assert client.get(f"/datasets/{derived}/schema").status_code == 200
        assert client.get(f"/datasets/{derived}/profile").status_code == 200
        assert client.get(f"/datasets/{derived}/quality").status_code == 200
        preview = client.get(f"/datasets/{derived}/preview?limit=2")
        assert preview.status_code == 200
        assert preview.json()["columns"] == ["region", "score"]

        analysis = client.post(
            f"/datasets/{derived}/analysis", json={"operation": "count_rows"}
        )
        assert analysis.status_code == 200
        assert analysis.json()["rows"] == [{"row_count": 4}]

        # A derived version is itself a valid preview source.
        second = client.post(
            f"/datasets/{derived}/preparations/preview",
            json={"operations": [{"kind": "drop_duplicates"}]},
        )
        assert second.status_code == 200


def test_apply_chains_versions(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id, operation_id="op-chain-01").json()[
            "dataset_id"
        ]
        second = _apply(
            client,
            first,
            plan={"operations": [{"kind": "drop_duplicates"}]},
            operation_id="op-chain-02",
        ).json()["dataset_id"]

        versions = client.get(f"/datasets/{second}/versions").json()

    assert versions["complete"] is True
    assert [entry["dataset_id"] for entry in versions["versions"]] == [
        source_id,
        first,
        second,
    ]
    assert versions["versions"][0]["is_source"] is True
    assert versions["versions"][1]["parent_dataset_id"] == source_id
    assert versions["versions"][2]["parent_dataset_id"] == first
    assert versions["versions"][2]["plan_hash"] is not None


def test_versions_of_a_source_dataset_is_a_single_entry(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        versions = client.get(f"/datasets/{source_id}/versions").json()

    assert versions["complete"] is True
    assert len(versions["versions"]) == 1
    assert versions["versions"][0]["is_source"] is True


# ---------------------------------------------------------------------------
# Type preservation
# ---------------------------------------------------------------------------


def _typed_workbook() -> bytes:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["when", "amount", "flag"])
    worksheet.append([datetime(2024, 1, 1, 9, 30), 5, True])
    worksheet.append([None, None, None])
    worksheet.append([datetime(2024, 3, 1), 7, False])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_datetime_columns_survive_persistence(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, dataset_storage_dir=tmp_path / "sessions"
    )

    with TestClient(create_app(settings)) as client:
        uploaded = client.post(
            "/datasets",
            files={
                "file": (
                    "typed.xlsx",
                    _typed_workbook(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        source_id = uploaded.json()["dataset_id"]
        derived = _apply(
            client,
            source_id,
            plan={"operations": [{"kind": "drop_duplicates"}]},
        ).json()["dataset_id"]

    # Read the persisted version back from disk: a CSV round-trip would have
    # turned this column into text without the stored kinds.
    loaded = DatasetSessionStore(settings).load_dataset(derived)

    assert str(loaded["when"].dtype).startswith("datetime64")
    assert loaded["when"].isna().sum() == 1
    assert loaded["when"].iloc[0] == pd.Timestamp("2024-01-01 09:30:00")


def test_nullable_types_survive_persistence(tmp_path: Path) -> None:
    """CSV cannot carry these dtypes, so the stored kinds must restore them."""

    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n2\n"))
    frame = pd.DataFrame(
        {
            "ni": pd.array([1, None, 3], dtype="Int64"),
            "nb": pd.array([True, None, False], dtype="boolean"),
            "ns": pd.array(["x", None, "z"], dtype="string"),
            "dt": pd.to_datetime(["2024-01-01", None, "2024-03-01"]),
        }
    )

    metadata, created = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-types-01",
        plan_hash="a" * 64,
        effects=[],
    )
    reloaded = store.load_dataset(metadata.dataset_id)

    assert created is True
    assert reloaded.dtypes.astype(str).to_dict() == frame.dtypes.astype(str).to_dict()
    assert reloaded.equals(frame)


# ---------------------------------------------------------------------------
# Idempotency
# ---------------------------------------------------------------------------


def test_repeating_an_apply_replays_the_original_version(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id)
        sessions_after_first = _sessions(tmp_path)
        second = _apply(client, source_id)

    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["created"] is False
    assert second.json()["dataset_id"] == first.json()["dataset_id"]
    # A replay must not create a second stored version.
    assert sessions_after_first == _sessions(tmp_path)


def test_same_operation_id_with_a_different_plan_conflicts(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        assert _apply(client, source_id).status_code == 201

        conflict = _apply(
            client,
            source_id,
            plan={"operations": [{"kind": "drop_duplicates"}]},
        )

    assert conflict.status_code == 409
    assert conflict.json()["error"] == "preparation_conflict"


def test_same_operation_id_with_a_different_source_conflicts(tmp_path: Path) -> None:
    # A plan that is valid for both sources, so the request reaches the
    # idempotency check instead of failing validation first.
    universal = {"operations": [{"kind": "drop_duplicates"}]}

    with TestClient(_app(tmp_path)) as client:
        first_source = _upload(client, SALES)
        second_source = _upload(client, b"a,b\n1,2\n3,4\n", name="other.csv")
        assert _apply(client, first_source, plan=universal).status_code == 201

        conflict = _apply(client, second_source, plan=universal)

    assert conflict.status_code == 409
    assert conflict.json()["error"] == "preparation_conflict"


def test_concurrent_duplicate_applies_create_one_version(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        before = _sessions(tmp_path)

        def run(_index: int) -> tuple[int, str]:
            response = _apply(client, source_id)
            return response.status_code, response.json()["dataset_id"]

        with ThreadPoolExecutor(max_workers=6) as executor:
            results = list(executor.map(run, range(6)))

        created = [status for status, _ in results if status == 201]
        identifiers = {identifier for _, identifier in results}
        after = _sessions(tmp_path)

    assert len(created) == 1
    assert len(identifiers) == 1
    assert len(after) == len(before) + 1


def test_a_deleted_result_is_a_conflict_not_a_success(tmp_path: Path) -> None:
    """A replay must never hand back an identifier that no longer resolves."""

    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        derived = _apply(client, source_id).json()["dataset_id"]
        assert client.delete(f"/datasets/{derived}").status_code == 204

        replay = _apply(client, source_id)

    assert replay.status_code == 409
    assert replay.json()["error"] == "preparation_conflict"


def test_idempotency_survives_a_new_store_instance(tmp_path: Path) -> None:
    """The record is persisted, not held in request memory."""

    settings = Settings(
        _env_file=None, dataset_storage_dir=tmp_path / "sessions"
    )
    with TestClient(create_app(settings)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id).json()["dataset_id"]

    # A brand-new application over the same storage root must still replay.
    with TestClient(create_app(settings)) as client:
        replay = _apply(client, source_id)

    assert replay.status_code == 200
    assert replay.json()["dataset_id"] == first


# ---------------------------------------------------------------------------
# Failure safety and limits
# ---------------------------------------------------------------------------


def test_a_failed_write_leaves_no_partial_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        before = _sessions(tmp_path)

        def explode(*_args, **_kwargs):
            raise OSError("disk full")

        monkeypatch.setattr(pd.DataFrame, "to_csv", explode)

        response = _apply(client, source_id)

        after = _sessions(tmp_path)
        index = tmp_path / "sessions" / "operations.json"

    assert response.status_code == 500
    assert response.json()["error"] == "dataset_storage_error"
    # No orphaned session directory and no idempotency record for a failed write.
    assert after == before
    assert not index.exists() or "op-00000001" not in index.read_text()


def test_capacity_limit_still_applies(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path, max_active_dataset_sessions=1)) as client:
        source_id = _upload(client, SALES)
        response = _apply(client, source_id)

    assert response.status_code == 503
    assert response.json()["error"] == "dataset_capacity_reached"


def test_apply_rejects_an_invalid_plan(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        response = _apply(
            client,
            source_id,
            plan={"operations": [{"kind": "drop_columns", "columns": ["absent"]}]},
        )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_preparation_plan"


def test_apply_returns_not_found_for_an_unknown_dataset(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = _apply(client, "0" * 32)

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


def test_apply_returns_not_found_for_an_expired_source(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        source_id = _upload(client, SALES)
        app.state.dataset_store = DatasetSessionStore(
            app.state.settings,
            clock=lambda: datetime.now(timezone.utc) + timedelta(days=2),
        )
        response = _apply(client, source_id)

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


@pytest.mark.parametrize(
    "operation_id",
    ["short", "has space here", "op-" + "x" * 80, ""],
)
def test_apply_rejects_a_malformed_operation_id(
    tmp_path: Path, operation_id: str
) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        response = _apply(client, source_id, operation_id=operation_id)

    assert response.status_code == 422


# ---------------------------------------------------------------------------
# Undo by reactivating a parent
# ---------------------------------------------------------------------------


def test_parent_version_can_be_reactivated_without_changing_contents(
    tmp_path: Path,
) -> None:
    """Reactivating is selecting an ancestor id; nothing stored may change."""

    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        original = client.get(f"/datasets/{source_id}/preview?limit=100").json()
        derived = _apply(client, source_id).json()["dataset_id"]

        # The parent is still a first-class dataset: selecting it restores it.
        reactivated = client.get(f"/datasets/{source_id}/preview?limit=100").json()
        versions = client.get(f"/datasets/{derived}/versions").json()

    assert reactivated == original
    assert {entry["dataset_id"] for entry in versions["versions"]} == {
        source_id,
        derived,
    }


def test_deleting_a_version_does_not_affect_its_parent(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        original = client.get(f"/datasets/{source_id}/preview?limit=100").json()
        derived = _apply(client, source_id).json()["dataset_id"]

        assert client.delete(f"/datasets/{derived}").status_code == 204

        assert client.get(f"/datasets/{source_id}").status_code == 200
        assert (
            client.get(f"/datasets/{source_id}/preview?limit=100").json() == original
        )


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_preview_still_does_not_persist(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        before = _sessions(tmp_path)
        preview = client.post(
            f"/datasets/{source_id}/preparations/preview", json=PLAN
        )
        after = _sessions(tmp_path)

    assert preview.status_code == 200
    assert after == before


# ---------------------------------------------------------------------------
# Lossless persistence (audit findings 1 and 2)
# ---------------------------------------------------------------------------


def _mixed_workbook() -> bytes:
    """An XLSX column holding both numbers and text in one column."""

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["mixed"])
    worksheet.append([1])
    worksheet.append(["x"])
    worksheet.append([2])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_mixed_object_column_survives_persistence(tmp_path: Path) -> None:
    """CSV would stringify the numbers; the stored version must not."""

    with TestClient(_app(tmp_path)) as client:
        uploaded = client.post(
            "/datasets",
            files={
                "file": (
                    "mixed.xlsx",
                    _mixed_workbook(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        source_id = uploaded.json()["dataset_id"]
        plan = {"operations": [{"kind": "drop_duplicates"}]}
        preview = client.post(
            f"/datasets/{source_id}/preparations/preview", json=plan
        ).json()
        derived = _apply(client, source_id, plan=plan).json()["dataset_id"]
        reloaded = client.get(f"/datasets/{derived}/preview?limit=10").json()

    assert preview["rows"] == [
        {"mixed": 1},
        {"mixed": "x"},
        {"mixed": 2},
    ]
    # Preview and the persisted version must agree, value and type.
    assert reloaded["rows"] == preview["rows"]


def test_empty_string_is_not_turned_into_missing(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(
            client, b"name,score\na,1\n,2\nb,3\n", name="names.csv"
        )
        plan = {"operations": [{"kind": "fill_missing", "column": "name", "value": ""}]}
        preview = client.post(
            f"/datasets/{source_id}/preparations/preview", json=plan
        ).json()
        derived = _apply(client, source_id, plan=plan).json()["dataset_id"]
        reloaded = client.get(f"/datasets/{derived}/preview?limit=10").json()

    assert [row["name"] for row in preview["rows"]] == ["a", "", "b"]
    assert [row["name"] for row in reloaded["rows"]] == ["a", "", "b"]
    assert reloaded["rows"] == preview["rows"]


def test_ordinary_frames_stay_in_the_compact_csv_format(tmp_path: Path) -> None:
    """Only a frame that CSV cannot represent switches format."""

    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        derived = _apply(client, source_id).json()["dataset_id"]
        metadata = client.get(f"/datasets/{derived}").json()

    assert metadata["file_type"] == "csv"
    assert metadata["filename"].endswith("-prepared.csv")


# ---------------------------------------------------------------------------
# Categorical type preservation (audit finding 3)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "series",
    [
        pd.Series(pd.Categorical(["a", "b", "a"])),
        pd.Series(
            pd.Categorical(["a", "b", "a"], dtype=pd.CategoricalDtype(["a", "b", "c"]))
        ),
        pd.Series(
            pd.Categorical(
                ["lo", "hi", "lo"],
                dtype=pd.CategoricalDtype(["lo", "mid", "hi"], ordered=True),
            )
        ),
        pd.Series(pd.Categorical(["a", None, "a"])),
        pd.Series(pd.Categorical([1, 2, 1])),
    ],
    ids=["basic", "unused", "ordered", "with-null", "integer-labels"],
)
def test_categorical_types_round_trip_exactly(
    tmp_path: Path, series: pd.Series
) -> None:
    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    frame = pd.DataFrame({"v": series})

    metadata, _ = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-cat-round",
        plan_hash="a" * 64,
        effects=[],
    )
    reloaded = store.load_dataset(metadata.dataset_id)

    assert reloaded["v"].dtype == frame["v"].dtype
    assert list(reloaded["v"].dtype.categories) == list(series.dtype.categories)
    assert reloaded["v"].dtype.ordered == series.dtype.ordered
    assert reloaded.equals(frame)


def test_a_categorical_keeps_unused_categories_and_ordering(tmp_path: Path) -> None:
    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    dtype = pd.CategoricalDtype(["lo", "mid", "hi", "unused"], ordered=True)
    frame = pd.DataFrame({"v": pd.Series(["lo", "hi", None], dtype=dtype)})

    metadata, _ = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-cat-unused",
        plan_hash="a" * 64,
        effects=[],
    )
    reloaded = store.load_dataset(metadata.dataset_id)

    assert list(reloaded["v"].dtype.categories) == ["lo", "mid", "hi", "unused"]
    assert reloaded["v"].dtype.ordered is True


# ---------------------------------------------------------------------------
# Crash recovery (audit finding 4)
# ---------------------------------------------------------------------------


def test_a_crash_before_the_index_write_is_reconciled(tmp_path: Path) -> None:
    """A retry must adopt the version that was already written."""

    settings = Settings(
        _env_file=None, dataset_storage_dir=tmp_path / "sessions"
    )
    store = DatasetSessionStore(settings)
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n2\n"))
    frame = store.load_dataset(source.dataset_id)

    original, created = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-crash-window",
        plan_hash="a" * 64,
        effects=[],
    )
    assert created is True

    # Simulate the process stopping after metadata was written but before the
    # index replacement: the version exists, the record does not.
    store._write_operations(PreparationOperationIndex(operations=[]))

    adopted, created_again = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-crash-window",
        plan_hash="a" * 64,
        effects=[],
    )

    assert created_again is False
    assert adopted.dataset_id == original.dataset_id
    # The index was repaired, and no duplicate version was created.
    assert [record.operation_id for record in store._read_operations().operations] == [
        "op-crash-window"
    ]
    assert len([path for path in (tmp_path / "sessions").iterdir() if path.is_dir()]) == 2


def test_an_unreadable_orphan_is_never_adopted(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, dataset_storage_dir=tmp_path / "sessions"
    )
    store = DatasetSessionStore(settings)
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n2\n"))
    frame = store.load_dataset(source.dataset_id)
    broken, _ = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-broken-orphan",
        plan_hash="a" * 64,
        effects=[],
    )
    store._write_operations(PreparationOperationIndex(operations=[]))
    for path in (tmp_path / "sessions" / broken.dataset_id).glob("dataset.*"):
        path.write_text("not a dataset")

    replacement, created = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-broken-orphan",
        plan_hash="a" * 64,
        effects=[],
    )

    assert created is True
    assert replacement.dataset_id != broken.dataset_id
    assert len(store.load_dataset(replacement.dataset_id)) == 2


# ---------------------------------------------------------------------------
# Operation ID retention (audit finding 5)
# ---------------------------------------------------------------------------


def test_a_full_index_refuses_rather_than_forgetting_an_id(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None, dataset_storage_dir=tmp_path / "sessions"
    )
    store = DatasetSessionStore(settings)
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    frame = store.load_dataset(source.dataset_id)

    now = datetime.now(timezone.utc)
    store._write_operations(
        PreparationOperationIndex(
            operations=[
                PreparationOperationRecord(
                    operation_id=f"old-{index:05d}",
                    source_dataset_id=source.dataset_id,
                    plan_hash="b" * 64,
                    derived_dataset_id="0" * 32,
                    created_at=now,
                )
                for index in range(500)
            ]
        )
    )

    with pytest.raises(PreparationConflictError):
        store.persist_prepared_dataset(
            source.dataset_id,
            frame,
            operation_id="op-when-full",
            plan_hash="a" * 64,
            effects=[],
        )

    # Nothing was forgotten: the old identifiers are still recorded, including
    # after a restart over the same storage root.
    assert len(store._read_operations().operations) == 500
    restarted = DatasetSessionStore(settings)
    identifiers = {record.operation_id for record in restarted._read_operations().operations}
    assert "old-00000" in identifiers
    assert "old-00499" in identifiers


def test_an_accepted_id_stays_protected_at_capacity(tmp_path: Path) -> None:
    """Reuse must still conflict, not silently create a new version."""

    settings = Settings(
        _env_file=None, dataset_storage_dir=tmp_path / "sessions"
    )
    store = DatasetSessionStore(settings)
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    frame = store.load_dataset(source.dataset_id)
    accepted, _ = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-protected",
        plan_hash="a" * 64,
        effects=[],
    )

    with pytest.raises(PreparationConflictError):
        store.persist_prepared_dataset(
            source.dataset_id,
            frame,
            operation_id="op-protected",
            plan_hash="c" * 64,
            effects=[],
        )

    assert store.load_dataset(accepted.dataset_id) is not None


# ---------------------------------------------------------------------------
# Ambiguous orphan reconciliation (final review, fix 1)
# ---------------------------------------------------------------------------


def _forge_second_orphan(
    root: Path, original_id: str, new_id: str, *, corrupt: bool = False
) -> Path:
    """Copy a derived version to a second id, as a crash could leave it."""

    duplicate = root / new_id
    shutil.copytree(root / original_id, duplicate)
    metadata_path = duplicate / "metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    metadata["dataset_id"] = new_id
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    if corrupt:
        for path in duplicate.glob("dataset.*"):
            path.write_text("not a dataset", encoding="utf-8")
    return duplicate


def test_two_valid_orphans_are_refused(tmp_path: Path) -> None:
    """Ambiguity must be a conflict, never a silent choice."""

    root = tmp_path / "sessions"
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id).json()["dataset_id"]
        app_store = client.app.state.dataset_store
        app_store._write_operations(PreparationOperationIndex(operations=[]))

        duplicate_id = "f" * 32
        _forge_second_orphan(root, first, duplicate_id)

        response = _apply(client, source_id)

    assert response.status_code == 409
    assert response.json()["error"] == "preparation_conflict"


def test_ambiguous_orphans_are_left_untouched(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id).json()["dataset_id"]
        app_store = client.app.state.dataset_store
        app_store._write_operations(PreparationOperationIndex(operations=[]))
        duplicate_id = "f" * 32
        _forge_second_orphan(root, first, duplicate_id)

        first_meta = (root / first / "metadata.json").read_text(encoding="utf-8")
        duplicate_meta = (root / duplicate_id / "metadata.json").read_text(
            encoding="utf-8"
        )
        first_files = sorted(path.name for path in (root / first).iterdir())

        _apply(client, source_id)

        # Neither candidate was adopted, deleted, or rewritten.
        assert (root / first).exists()
        assert (root / duplicate_id).exists()
        assert (root / first / "metadata.json").read_text(encoding="utf-8") == first_meta
        assert (root / duplicate_id / "metadata.json").read_text(
            encoding="utf-8"
        ) == duplicate_meta
        assert sorted(path.name for path in (root / first).iterdir()) == first_files
        # The index was not touched either.
        assert app_store._read_operations().operations == []


def test_an_unreadable_candidate_does_not_block_adoption(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id).json()["dataset_id"]
        app_store = client.app.state.dataset_store
        app_store._write_operations(PreparationOperationIndex(operations=[]))
        _forge_second_orphan(root, first, "e" * 32, corrupt=True)

        response = _apply(client, source_id)

    # One readable match is enough: the corrupt directory is not a match.
    assert response.status_code == 200
    assert response.json()["dataset_id"] == first
    assert response.json()["created"] is False


def test_repeated_ambiguous_requests_stay_deterministic(tmp_path: Path) -> None:
    root = tmp_path / "sessions"
    with TestClient(_app(tmp_path)) as client:
        source_id = _upload(client, SALES)
        first = _apply(client, source_id).json()["dataset_id"]
        app_store = client.app.state.dataset_store
        app_store._write_operations(PreparationOperationIndex(operations=[]))
        _forge_second_orphan(root, first, "f" * 32)

        responses = [_apply(client, source_id) for _ in range(3)]

    assert {response.status_code for response in responses} == {409}
    assert len({response.json()["message"] for response in responses}) == 1
    assert len([path for path in root.iterdir() if path.is_dir()]) == 3


# ---------------------------------------------------------------------------
# Legacy metadata compatibility (final review, fix 2)
# ---------------------------------------------------------------------------


def _write_legacy_metadata(
    directory: Path, kinds: list[str] | None = None
) -> str:
    """Rewrite a version's metadata in the pre-correction format."""

    path = directory / "metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["column_kinds"] = kinds or [
        column["dtype"] for column in metadata["columns"]
    ]
    metadata.pop("column_types", None)
    path.write_text(json.dumps(metadata), encoding="utf-8")
    return path.read_text(encoding="utf-8")


def test_legacy_metadata_still_loads(tmp_path: Path) -> None:
    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    frame = pd.DataFrame(
        {
            "ni": pd.array([1, None], dtype="Int64"),
            "text": pd.array(["x", "y"], dtype="string"),
            "when": pd.to_datetime(["2024-01-01", "2024-02-01"]),
        }
    )
    metadata, _ = store.persist_prepared_dataset(
        source.dataset_id,
        frame,
        operation_id="op-legacy-read",
        plan_hash="a" * 64,
        effects=[],
    )
    _write_legacy_metadata(tmp_path / "sessions" / metadata.dataset_id)

    reloaded = store.load_dataset(metadata.dataset_id)

    assert reloaded.equals(frame)
    assert reloaded.dtypes.astype(str).to_dict() == frame.dtypes.astype(str).to_dict()


def test_reading_legacy_metadata_does_not_rewrite_it(tmp_path: Path) -> None:
    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    metadata, _ = store.persist_prepared_dataset(
        source.dataset_id,
        pd.DataFrame({"v": ["x", "y"]}),
        operation_id="op-legacy-frozen",
        plan_hash="a" * 64,
        effects=[],
    )
    directory = tmp_path / "sessions" / metadata.dataset_id
    before = _write_legacy_metadata(directory)

    store.load_dataset(metadata.dataset_id)
    store.get_metadata(metadata.dataset_id)

    assert (directory / "metadata.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    "kinds",
    [["category"], ["not_a_dtype"], ["object", "object"]],
    ids=["categorical", "unknown-dtype", "length-mismatch"],
)
def test_unsupported_legacy_metadata_fails_without_deleting(
    tmp_path: Path, kinds: list[str]
) -> None:
    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    metadata, _ = store.persist_prepared_dataset(
        source.dataset_id,
        pd.DataFrame({"v": ["x", "y"]}),
        operation_id="op-legacy-bad",
        plan_hash="a" * 64,
        effects=[],
    )
    directory = tmp_path / "sessions" / metadata.dataset_id
    _write_legacy_metadata(directory, kinds)

    with pytest.raises(DatasetStorageError):
        store.load_dataset(metadata.dataset_id)

    # A recognised legacy format must never be treated as corruption.
    assert directory.exists()
    assert (directory / "metadata.json").exists()


def test_new_metadata_uses_column_types_only(tmp_path: Path) -> None:
    store = DatasetSessionStore(
        Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    )
    source = store.create_dataset("src.csv", BytesIO(b"a\n1\n"))
    metadata, _ = store.persist_prepared_dataset(
        source.dataset_id,
        pd.DataFrame({"v": ["x", "y"]}),
        operation_id="op-new-format",
        plan_hash="a" * 64,
        effects=[],
    )

    written = json.loads(
        (tmp_path / "sessions" / metadata.dataset_id / "metadata.json").read_text(
            encoding="utf-8"
        )
    )

    assert "column_types" in written
    assert "column_kinds" not in written
