"""Focused resource and storage safety checks for the data engine."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import os
import struct
import threading
from dataclasses import replace
from io import BytesIO
from pathlib import Path
import subprocess
import uuid
import zipfile

from fastapi.testclient import TestClient
from openpyxl import Workbook
import pytest
from starlette.formparsers import MultiPartException

from datapilot.api.app import create_app
from datapilot.api.middleware import RequestBodyLimitMiddleware
from datapilot.core.errors import (
    DatasetCapacityError,
    DatasetNotFoundError,
    DatasetStorageError,
    InvalidDatasetError,
    UnsupportedDatasetError,
    UploadTooLargeError,
)
from datapilot.core.settings import Settings
from datapilot.data.ingestion import _read_xlsx, read_dataset
from datapilot.data.session_store import DatasetSessionStore
from datapilot.data.validation import (
    DEFAULT_DATASET_LIMITS,
    validate_xlsx_container,
)


def _make_junction(link: Path, target: Path) -> bool:
    """Create a Windows directory junction; return False when unsupported."""

    result = subprocess.run(
        ["cmd", "/c", "mklink", "/J", str(link), str(target)],
        capture_output=True,
        text=True,
        check=False,
    )
    return result.returncode == 0 and link.exists()


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )


def _xlsx_bytes(rows: list[list[object]]) -> bytes:
    workbook = Workbook()
    worksheet = workbook.active
    for row in rows:
        worksheet.append(row)
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


_UNSUPPORTED_ZIP_METHOD = 99


def _xlsx_bytes_with_unsupported_compression(rows: list[list[object]]) -> bytes:
    """Build a structurally valid XLSX whose ZIP members use an unknown method.

    ``zipfile`` refuses to *write* an unknown compression method, so a valid
    archive is written first and its local/central header method fields are
    then patched. Reading any member raises ``NotImplementedError``.
    """

    data = bytearray(_xlsx_bytes(rows))
    for offset in range(len(data) - 4):
        signature = bytes(data[offset : offset + 4])
        if signature == b"PK\x03\x04":  # local file header
            struct.pack_into("<H", data, offset + 8, _UNSUPPORTED_ZIP_METHOD)
        elif signature == b"PK\x01\x02":  # central directory entry
            struct.pack_into("<H", data, offset + 10, _UNSUPPORTED_ZIP_METHOD)
    return bytes(data)


def test_csv_row_column_cell_count_and_text_limits(tmp_path: Path) -> None:
    path = tmp_path / "sample.csv"
    path.write_text("a,b\n123,456\n789,012\n", encoding="utf-8")

    cases = (
        replace(DEFAULT_DATASET_LIMITS, max_rows=1),
        replace(DEFAULT_DATASET_LIMITS, max_columns=1),
        replace(DEFAULT_DATASET_LIMITS, max_cells=5),
        replace(DEFAULT_DATASET_LIMITS, max_cell_text_length=2),
    )
    for limits in cases:
        with pytest.raises(InvalidDatasetError):
            read_dataset(path, limits=limits)


@pytest.mark.parametrize(
    ("limit_changes", "message"),
    [
        ({"max_xlsx_zip_members": 1}, "member count"),
        ({"max_xlsx_uncompressed_size_bytes": 1}, "uncompressed size"),
        ({"max_xlsx_compression_ratio": 1.01}, "compression ratio"),
    ],
)
def test_xlsx_zip_resource_limits(
    tmp_path: Path,
    limit_changes: dict[str, int | float],
    message: str,
) -> None:
    path = tmp_path / "sample.xlsx"
    path.write_bytes(_xlsx_bytes([["name"], ["value"]]))
    limits = replace(DEFAULT_DATASET_LIMITS, **limit_changes)

    with pytest.raises(InvalidDatasetError, match=message):
        validate_xlsx_container(path, limits)


def test_xlsx_unsupported_zip_compression_is_invalid_dataset(
    tmp_path: Path,
) -> None:
    """Unsupported compression is a bad upload, not an internal error."""

    path = tmp_path / "unsupported.xlsx"
    path.write_bytes(_xlsx_bytes_with_unsupported_compression([["name"], ["value"]]))

    with pytest.raises(InvalidDatasetError):
        validate_xlsx_container(path)
    with pytest.raises(InvalidDatasetError):
        read_dataset(path)


def test_read_xlsx_converts_unsupported_compression_to_invalid_dataset(
    tmp_path: Path,
) -> None:
    """The reader is safe on its own, not only behind container validation."""

    path = tmp_path / "unsupported.xlsx"
    path.write_bytes(_xlsx_bytes_with_unsupported_compression([["name"], ["value"]]))

    with pytest.raises(InvalidDatasetError):
        _read_xlsx(path, DEFAULT_DATASET_LIMITS)


def test_api_rejects_xlsx_with_unsupported_compression(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    with TestClient(create_app(settings)) as client:
        response = client.post(
            "/datasets",
            files={
                "file": (
                    "unsupported.xlsx",
                    _xlsx_bytes_with_unsupported_compression(
                        [["name"], ["value"]]
                    ),
                    "application/vnd.openxmlformats-officedocument"
                    ".spreadsheetml.sheet",
                )
            },
        )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_dataset"
    if settings.dataset_storage_dir.exists():
        assert list(settings.dataset_storage_dir.iterdir()) == []


def test_xlsx_rejects_data_beyond_header_width(tmp_path: Path) -> None:
    path = tmp_path / "wide.xlsx"
    path.write_bytes(_xlsx_bytes([["first", "second"], [1, 2, 3]]))

    with pytest.raises(InvalidDatasetError, match="beyond the header width"):
        read_dataset(path)


def test_xlsx_rejects_macro_markers_and_never_evaluates_formulas(
    tmp_path: Path,
) -> None:
    path = tmp_path / "macro.xlsx"
    path.write_bytes(_xlsx_bytes([["value"], ["=1+2"]]))
    with zipfile.ZipFile(path, "a") as workbook:
        workbook.writestr("xl/vbaProject.bin", b"not executable")

    with pytest.raises(UnsupportedDatasetError, match="Macro-enabled"):
        read_dataset(path)

    formula_path = tmp_path / "formula.xlsx"
    formula_path.write_bytes(_xlsx_bytes([["value"], ["=1+2"]]))
    assert read_dataset(formula_path).iloc[0, 0] is None


def test_concurrent_uploads_cannot_exceed_aggregate_storage_capacity(
    tmp_path: Path,
) -> None:
    """Eight simultaneous uploads may occupy two slots worth of storage.

    A barrier starts every worker together; no sleeps or timing thresholds are
    used. The store's lock serialises the capacity check and staging, so the
    accepted count is deterministic even though the winning threads are not.
    """

    content = b"value\none\n"
    workers = 8
    store = DatasetSessionStore(
        _settings(tmp_path, max_dataset_storage_bytes=2 * len(content))
    )
    barrier = threading.Barrier(workers)

    def upload(_index: int) -> object | None:
        barrier.wait()
        try:
            return store.create_dataset("data.csv", BytesIO(content))
        except DatasetCapacityError:
            return None

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(upload, range(workers)))

    accepted = [result for result in results if result is not None]
    assert len(accepted) == 2
    assert len(results) - len(accepted) == workers - 2

    sessions = list(store._root.iterdir())
    assert len(sessions) == 2
    for session in sessions:
        assert sorted(entry.name for entry in session.iterdir()) == [
            "dataset.csv",
            "metadata.json",
        ]
    assert store._storage_usage() == (2, 2 * len(content))

    for metadata in accepted:
        assert store.load_dataset(metadata.dataset_id).iloc[0, 0] == "one"


def test_failed_upload_leaves_no_session_and_capacity_is_enforced(
    tmp_path: Path,
) -> None:
    store = DatasetSessionStore(_settings(tmp_path, max_active_dataset_sessions=1))
    with pytest.raises(InvalidDatasetError):
        store.create_dataset("bad.csv", BytesIO(b"a,b\n1\n"))
    assert list(store._root.iterdir()) == []

    first = store.create_dataset("first.csv", BytesIO(b"value\none\n"))
    with pytest.raises(DatasetCapacityError):
        store.create_dataset("second.csv", BytesIO(b"value\ntwo\n"))
    assert list(store._root.iterdir()) == [store._root / first.dataset_id]


def test_cleanup_removes_corrupt_and_orphaned_managed_sessions(
    tmp_path: Path,
) -> None:
    store = DatasetSessionStore(_settings(tmp_path))
    corrupt = store._root / uuid.uuid4().hex
    corrupt.mkdir()
    (corrupt / "metadata.json").write_text("{", encoding="utf-8")
    (corrupt / "upload.tmp").write_bytes(b"partial")

    orphan = store._root / uuid.uuid4().hex
    orphan.mkdir()
    (orphan / "dataset.csv").write_bytes(b"orphan")

    unknown = store._root / uuid.uuid4().hex
    unknown.mkdir()
    (unknown / "operator.txt").write_text("leave alone", encoding="utf-8")

    assert store.cleanup_expired() == 2
    assert not corrupt.exists()
    assert not orphan.exists()
    assert unknown.exists()


def test_malformed_metadata_and_expiry_are_rejected(tmp_path: Path) -> None:
    store = DatasetSessionStore(_settings(tmp_path))
    session = store.create_dataset("data.csv", BytesIO(b"value\none\n"))
    metadata_path = store._root / session.dataset_id / "metadata.json"
    metadata_path.write_text(
        '{"dataset_id":"'
        + session.dataset_id
        + '","filename":"x.csv","file_type":"csv","row_count":-1,'
        '"column_count":0,"columns":[],"created_at":"2026-01-01T00:00:00",'
        '"expires_at":"2026-01-02T00:00:00Z"}',
        encoding="utf-8",
    )

    with pytest.raises(DatasetNotFoundError):
        store.get_metadata(session.dataset_id)
    assert not (store._root / session.dataset_id).exists()


def test_chunked_request_body_limit_is_enforced() -> None:
    async def run_middleware() -> list[dict[str, object]]:
        chunks = [b"1234", b"5678", b"90"]
        response_messages: list[dict[str, object]] = []
        index = 0

        async def app(scope, receive, send):
            try:
                while True:
                    message = await receive()
                    if (
                        message["type"] == "http.request"
                        and not message["more_body"]
                    ):
                        return
            except MultiPartException:
                await send(
                    {
                        "type": "http.response.start",
                        "status": 400,
                        "headers": [(b"content-type", b"application/json")],
                    }
                )
                await send(
                    {
                        "type": "http.response.body",
                        "body": b'{"detail":"too large"}',
                        "more_body": False,
                    }
                )

        async def receive():
            nonlocal index
            if index >= len(chunks):
                return {"type": "http.disconnect"}
            body = chunks[index]
            index += 1
            return {
                "type": "http.request",
                "body": body,
                "more_body": index < len(chunks),
            }

        async def send(message):
            response_messages.append(message)

        middleware = RequestBodyLimitMiddleware(app, max_request_body_bytes=8)
        await middleware(
            {
                "type": "http",
                "method": "POST",
                "path": "/datasets",
                "headers": [],
            },
            receive,
            send,
        )
        return response_messages

    responses = asyncio.run(run_middleware())
    assert responses[0]["status"] == 413
    assert responses[1]["body"] == (
        b'{"error":"upload_too_large",'
        b'"message":"The uploaded file exceeds the configured size limit."}'
    )


def test_request_body_limit_and_upload_file_closure(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        max_upload_size_bytes=16,
        max_multipart_overhead_bytes=1024,
    )
    app = create_app(settings)
    store = app.state.dataset_store
    original_create = store.create_dataset
    received_files = []

    def capture_file(filename, source):
        received_files.append(source)
        return original_create(filename, source)

    store.create_dataset = capture_file
    with TestClient(app) as client:
        response = client.post(
            "/datasets",
            files={"file": ("large.csv", b"x" * 1024, "text/csv")},
        )
        assert response.status_code == 413
        assert received_files == []

        good = client.post(
            "/datasets",
            files={"file": ("good.csv", b"value\none\n", "text/csv")},
        )
        assert good.status_code == 201
        assert received_files[-1].closed

        bad = client.post(
            "/datasets",
            files={"file": ("bad.csv", b"a,b\n1\n", "text/csv")},
        )
        assert bad.status_code == 400
        assert received_files[-1].closed


def test_upload_file_size_limit_cleans_partial_session(
    tmp_path: Path,
) -> None:
    store = DatasetSessionStore(_settings(tmp_path, max_upload_size_bytes=8))
    source = BytesIO(b"value\nthis is too large\n")
    with pytest.raises(UploadTooLargeError):
        store.create_dataset("large.csv", source)
    assert list(store._root.iterdir()) == []


def test_junction_session_directory_is_never_traversed_or_removed(
    tmp_path: Path,
) -> None:
    store = DatasetSessionStore(_settings(tmp_path))
    outside = tmp_path / "outside"
    outside.mkdir()
    keep = outside / "keep.txt"
    keep.write_text("keep", encoding="utf-8")

    session_name = "b" * 32
    link = store._root / session_name
    if not _make_junction(link, outside):
        pytest.skip("Directory junctions are not supported in this environment.")

    try:
        assert store.cleanup_expired() == 0
        assert keep.read_text(encoding="utf-8") == "keep"
        with pytest.raises(DatasetNotFoundError):
            store.get_metadata(session_name)
    finally:
        # Remove the reparse point itself; the target contents are untouched.
        os.rmdir(link)


def test_symlink_storage_root_is_rejected_and_target_is_untouched(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    keep = target / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    link = tmp_path / "linked-sessions"
    try:
        link.symlink_to(target, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("Directory symlinks are not supported in this environment.")

    with pytest.raises(DatasetStorageError, match="unavailable"):
        DatasetSessionStore(Settings(_env_file=None, dataset_storage_dir=link))

    assert keep.read_text(encoding="utf-8") == "keep"
    assert list(target.iterdir()) == [keep]


def test_junction_storage_root_is_rejected_and_target_is_untouched(
    tmp_path: Path,
) -> None:
    target = tmp_path / "target"
    target.mkdir()
    keep = target / "keep.txt"
    keep.write_text("keep", encoding="utf-8")
    link = tmp_path / "junction-sessions"
    if not _make_junction(link, target):
        pytest.skip("Directory junctions are not supported in this environment.")

    try:
        with pytest.raises(DatasetStorageError, match="unavailable"):
            DatasetSessionStore(Settings(_env_file=None, dataset_storage_dir=link))
        assert keep.read_text(encoding="utf-8") == "keep"
        assert list(target.iterdir()) == [keep]
    finally:
        # Remove only the reparse point; never delete the target directory.
        os.rmdir(link)


def test_nonexisting_root_under_a_junction_parent_is_created(tmp_path: Path) -> None:
    """Only the configured root is checked; symlinked parents stay valid."""

    parent = tmp_path / "parent"
    parent.mkdir()
    target = tmp_path / "target"
    target.mkdir()
    link = parent / "linked-parent"
    if not _make_junction(link, target):
        pytest.skip("Directory junctions are not supported in this environment.")

    try:
        configured = link / "sessions"
        store = DatasetSessionStore(
            Settings(_env_file=None, dataset_storage_dir=configured)
        )
        assert store._root == (target / "sessions").resolve()
        assert store._root.is_dir()
    finally:
        created = target / "sessions"
        if created.is_dir():
            created.rmdir()
        os.rmdir(link)


def test_trailing_slash_upload_cannot_bypass_the_body_limit(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path,
        max_upload_size_bytes=16,
        max_multipart_overhead_bytes=1024,
    )
    app = create_app(settings)
    store = app.state.dataset_store
    calls: list[str] = []

    def capture_create(filename, source):
        calls.append(filename)
        raise AssertionError("oversized upload must never reach the store")

    store.create_dataset = capture_create

    with TestClient(app) as client:
        response = client.post(
            "/datasets/",
            files={"file": ("large.csv", b"x" * 1024, "text/csv")},
        )

    assert response.status_code == 413
    assert calls == []
    assert list(store._root.iterdir()) == []
