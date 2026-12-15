"""Focused tests for XLSX export bounds and store-lock duration.

These exercise ``DatasetSessionStore.export_dataset`` directly where locking is
observable, plus the real HTTP route for a derived typed-JSON version.
"""

from __future__ import annotations

import threading
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

from datapilot.api.app import create_app
from datapilot.core.errors import DatasetExportTooLargeError
from datapilot.core.settings import Settings
from datapilot.data.session_store import DatasetSessionStore

SALES = b"region,score\nnorth,10\nsouth,20\nnorth,10\nsouth,30\n"


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )


def _store(tmp_path: Path, **overrides: object) -> DatasetSessionStore:
    return DatasetSessionStore(_settings(tmp_path, **overrides))


def _upload(store: DatasetSessionStore, name: str = "sales.csv") -> str:
    return store.create_dataset(name, BytesIO(SALES)).dataset_id


def _xlsx_bytes() -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    for row in [["code", "amount"], [1, 10], ["x", 20], [2, 30]]:
        sheet.append(row)
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


# ---------------------------------------------------------------------------
# M1: pre-serialization bound
# ---------------------------------------------------------------------------


def test_obviously_oversized_xlsx_is_rejected_before_to_excel(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 4 rows x 2 columns = 8 cells. A 100-byte budget allows only 4 cells at
    # the documented 24-bytes-per-cell estimate, while the stored CSV is still
    # under 100 bytes and therefore loads normally.
    store = _store(tmp_path, max_upload_size_bytes=100)
    dataset_id = _upload(store)
    original = pd.DataFrame.to_excel
    calls: list[object] = []

    def spy(frame: pd.DataFrame, *args: object, **kwargs: object) -> object:
        calls.append(frame)
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_excel", spy)

    with pytest.raises(DatasetExportTooLargeError) as excinfo:
        store.export_dataset(dataset_id, "xlsx")

    assert excinfo.value.code == "dataset_export_too_large"
    assert excinfo.value.status_code == 413
    assert calls == []


def test_final_serialized_size_check_still_applies(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 8 cells fit the 200 // 24 = 8 cell pre-bound, so serialization starts;
    # the authoritative byte check must still reject the oversized result.
    store = _store(tmp_path, max_upload_size_bytes=200)
    dataset_id = _upload(store)
    calls: list[int] = []

    def oversized(frame: pd.DataFrame, buffer: BytesIO, *args: object, **kwargs: object) -> None:
        calls.append(1)
        buffer.write(b"x" * 201)

    monkeypatch.setattr(pd.DataFrame, "to_excel", oversized)

    with pytest.raises(DatasetExportTooLargeError) as excinfo:
        store.export_dataset(dataset_id, "xlsx")

    assert excinfo.value.code == "dataset_export_too_large"
    assert calls == [1]


def test_xlsx_serialization_uses_write_only_openpyxl(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    dataset_id = _upload(store)
    seen: dict[str, object] = {}
    original = pd.DataFrame.to_excel

    def spy(frame: pd.DataFrame, buffer: BytesIO, *args: object, **kwargs: object) -> object:
        seen.update(kwargs)
        return original(frame, buffer, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_excel", spy)

    data, metadata, chosen = store.export_dataset(dataset_id, "xlsx")

    assert chosen == "xlsx"
    assert metadata.dataset_id == dataset_id
    assert seen["engine"] == "openpyxl"
    assert seen["engine_kwargs"] == {"write_only": True}
    assert data.startswith(b"PK")


# ---------------------------------------------------------------------------
# M1: lock duration
# ---------------------------------------------------------------------------


def test_store_lock_is_released_during_xlsx_serialization(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = _store(tmp_path)
    dataset_id = _upload(store)
    original = pd.DataFrame.to_excel
    observations: dict[str, object] = {}

    def spy(frame: pd.DataFrame, *args: object, **kwargs: object) -> object:
        done = threading.Event()

        def read_from_another_thread() -> None:
            try:
                store.get_metadata(dataset_id)
                observations["ok"] = True
            except Exception as error:  # pragma: no cover - failure path
                observations["error"] = error
            finally:
                done.set()

        worker = threading.Thread(target=read_from_another_thread, daemon=True)
        worker.start()
        # If the export still held the store lock, this read could not finish.
        observations["acquired"] = done.wait(timeout=3.0)
        worker.join(timeout=1.0)
        if not observations["acquired"]:
            raise AssertionError("store lock was held during XLSX serialization")
        return original(frame, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "to_excel", spy)

    data, metadata, chosen = store.export_dataset(dataset_id, "xlsx")

    assert chosen == "xlsx"
    assert metadata.dataset_id == dataset_id
    assert data.startswith(b"PK")
    assert observations["acquired"] is True
    assert observations.get("ok") is True
    assert "error" not in observations


# ---------------------------------------------------------------------------
# M1: preserved export behavior
# ---------------------------------------------------------------------------


def test_csv_and_xlsx_exports_still_return_the_same_data(tmp_path: Path) -> None:
    store = _store(tmp_path)
    dataset_id = _upload(store)

    csv_data, _metadata, csv_format = store.export_dataset(dataset_id, "csv")
    xlsx_data, _metadata, xlsx_format = store.export_dataset(dataset_id, "xlsx")

    assert csv_format == "csv"
    assert csv_data == SALES
    assert xlsx_format == "xlsx"
    workbook = load_workbook(BytesIO(xlsx_data), read_only=True)
    rows = [list(row) for row in workbook.worksheets[0].iter_rows(values_only=True)]
    assert rows[0] == ["region", "score"]
    assert len(rows) == 5


def test_derived_typed_json_version_still_exports(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path))
    with TestClient(app) as client:
        uploaded = client.post(
            "/datasets",
            files={"file": ("mixed.xlsx", _xlsx_bytes(), "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
        )
        assert uploaded.status_code == 201
        source_id = uploaded.json()["dataset_id"]
        applied = client.post(
            f"/datasets/{source_id}/preparations/apply",
            json={
                "operation_id": "harden-json-01",
                "plan": {"version": 1, "operations": [{"kind": "drop_duplicates"}]},
            },
        )
        assert applied.status_code == 201
        derived_id = applied.json()["dataset_id"]
        assert client.get(f"/datasets/{derived_id}").json()["file_type"] == "json"

        as_csv = client.get(f"/datasets/{derived_id}/export?format=csv")
        as_xlsx = client.get(f"/datasets/{derived_id}/export?format=xlsx")

    assert as_csv.status_code == 200
    assert pd.read_csv(BytesIO(as_csv.content))["code"].tolist() == ["1", "x", "2"]
    assert as_xlsx.status_code == 200
    workbook = load_workbook(BytesIO(as_xlsx.content), read_only=True)
    rows = [list(row) for row in workbook.worksheets[0].iter_rows(values_only=True)]
    assert rows[0] == ["code", "amount"]
    assert len(rows) == 4
