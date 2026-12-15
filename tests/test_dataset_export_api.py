"""Dataset snapshot export: HTTP contract, storage behavior, and client.

The export endpoint returns the canonical stored file when it already matches
the requested format, and serialises the stored frame in memory otherwise. The
source dataset is never modified, and expiry/not-found/invalid-id behaviour is
the same as every other dataset read.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import httpx
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook, load_workbook

import frontend.api_client as api_client_module
from datapilot.api.app import create_app
from datapilot.api.routes.datasets import _content_disposition, _download_name
from datapilot.core.settings import Settings
from datapilot.data.session_store import DatasetSessionStore
from frontend.api_client import (
    MAX_DOWNLOAD_BYTES,
    ApiClient,
    DatasetDownload,
)
from frontend.errors import ErrorKind, FrontendError

SALES = b"region,score\nnorth,10\nsouth,20\nnorth,10\nsouth,30\n"


def _app(tmp_path: Path, **overrides: object):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )
    return create_app(settings)


def _upload(
    client: TestClient,
    contents: bytes,
    name: str = "sales.csv",
    content_type: str = "text/csv",
) -> str:
    uploaded = client.post(
        "/datasets",
        files={"file": (name, contents, content_type)},
    )
    assert uploaded.status_code == 201, uploaded.text
    return uploaded.json()["dataset_id"]


def _xlsx_bytes(rows: list[list[object]]) -> bytes:
    workbook = Workbook()
    sheet = workbook.active
    for row in rows:
        sheet.append(row)
    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def _transport_client(app) -> tuple[TestClient, ApiClient]:
    """An ApiClient whose transport forwards to the real in-process app."""

    test_client = TestClient(app)

    def handler(request: httpx.Request) -> httpx.Response:
        upstream = test_client.request(
            request.method,
            request.url.path,
            params=dict(request.url.params),
            content=request.content,
            headers={
                "content-type": request.headers.get("content-type", ""),
            },
        )
        return httpx.Response(
            upstream.status_code,
            content=upstream.content,
            headers=dict(upstream.headers),
        )

    client = ApiClient("http://backend.test", transport=httpx.MockTransport(handler))
    return test_client, client


# ---------------------------------------------------------------------------
# CSV passthrough
# ---------------------------------------------------------------------------


def test_csv_export_returns_the_canonical_file_unchanged(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)

        response = client.get(f"/datasets/{dataset_id}/export")

    assert response.status_code == 200
    assert response.content == SALES
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    disposition = response.headers["content-disposition"]
    assert disposition.startswith("attachment;")
    assert 'filename="sales.csv"' in disposition
    assert "filename*=UTF-8''sales.csv" in disposition


def test_explicit_csv_format_matches_the_default(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)

        explicit = client.get(f"/datasets/{dataset_id}/export?format=csv")
        default = client.get(f"/datasets/{dataset_id}/export")

    assert explicit.status_code == 200
    assert explicit.content == default.content == SALES


def test_export_does_not_modify_the_source_file(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        dataset_id = _upload(client, SALES)
        stored = tmp_path / "sessions" / dataset_id / "dataset.csv"
        before = stored.read_bytes()

        client.get(f"/datasets/{dataset_id}/export?format=csv")
        client.get(f"/datasets/{dataset_id}/export?format=xlsx")

        assert stored.read_bytes() == before == SALES


# ---------------------------------------------------------------------------
# XLSX export and format conversion
# ---------------------------------------------------------------------------


def test_csv_dataset_can_be_exported_as_xlsx(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)

        response = client.get(f"/datasets/{dataset_id}/export?format=xlsx")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    assert 'filename="sales.xlsx"' in response.headers["content-disposition"]
    workbook = load_workbook(BytesIO(response.content), read_only=True)
    sheet = workbook.worksheets[0]
    rows = [list(row) for row in sheet.iter_rows(values_only=True)]
    assert rows[0] == ["region", "score"]
    assert rows[1] == ["north", 10]
    assert len(rows) == 5


def test_xlsx_dataset_exports_the_stored_workbook_and_csv(tmp_path: Path) -> None:
    content = _xlsx_bytes([["region", "score"], ["north", 10], ["south", 20]])
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(
            client,
            content,
            name="book.xlsx",
            content_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
        )

        default = client.get(f"/datasets/{dataset_id}/export")
        as_csv = client.get(f"/datasets/{dataset_id}/export?format=csv")

    assert default.status_code == 200
    assert default.content == content
    assert 'filename="book.xlsx"' in default.headers["content-disposition"]

    assert as_csv.status_code == 200
    assert 'filename="book.csv"' in as_csv.headers["content-disposition"]
    frame = pd.read_csv(BytesIO(as_csv.content))
    assert list(frame.columns) == ["region", "score"]
    assert frame["score"].tolist() == [10, 20]


def test_a_typed_json_version_can_be_exported_as_csv_and_xlsx(
    tmp_path: Path,
) -> None:
    """A mixed-type column forces typed-JSON storage; export still works."""

    content = _xlsx_bytes([["code", "amount"], [1, 10], ["x", 20], [2, 30]])
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(
            client,
            content,
            name="mixed.xlsx",
            content_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
        )
        applied = client.post(
            f"/datasets/{dataset_id}/preparations/apply",
            json={
                "operation_id": "export-json-01",
                "plan": {"version": 1, "operations": [{"kind": "drop_duplicates"}]},
            },
        )
        assert applied.status_code == 201, applied.text
        derived_id = applied.json()["dataset_id"]
        derived_metadata = client.get(f"/datasets/{derived_id}").json()
        assert derived_metadata["file_type"] == "json"

        as_csv = client.get(f"/datasets/{derived_id}/export?format=csv")
        as_xlsx = client.get(f"/datasets/{derived_id}/export?format=xlsx")

    assert as_csv.status_code == 200
    assert 'filename="mixed-prepared.csv"' in as_csv.headers["content-disposition"]
    frame = pd.read_csv(BytesIO(as_csv.content))
    assert frame["code"].tolist() == ["1", "x", "2"]

    assert as_xlsx.status_code == 200
    assert 'filename="mixed-prepared.xlsx"' in as_xlsx.headers["content-disposition"]
    workbook = load_workbook(BytesIO(as_xlsx.content), read_only=True)
    rows = [list(row) for row in workbook.worksheets[0].iter_rows(values_only=True)]
    assert rows[0] == ["code", "amount"]
    assert len(rows) == 4


# ---------------------------------------------------------------------------
# Errors and bounds
# ---------------------------------------------------------------------------


def test_unknown_dataset_is_not_found(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/datasets/" + "0" * 32 + "/export")

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


def test_malformed_dataset_id_is_rejected(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/datasets/not-a-session/export")

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_session_id"


def test_expired_dataset_is_not_found(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        dataset_id = _upload(client, SALES)
        app.state.dataset_store = DatasetSessionStore(
            app.state.settings,
            clock=lambda: datetime.now(timezone.utc) + timedelta(days=2),
        )
        response = client.get(f"/datasets/{dataset_id}/export")

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


def test_invalid_export_format_is_rejected(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = client.get(f"/datasets/{dataset_id}/export?format=pdf")

    assert response.status_code == 422
    assert response.json()["error"] == "request_validation_failed"


def test_export_that_exceeds_the_size_limit_is_refused(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path, max_upload_size_bytes=200)) as client:
        dataset_id = _upload(client, SALES)

        csv_export = client.get(f"/datasets/{dataset_id}/export?format=csv")
        xlsx_export = client.get(f"/datasets/{dataset_id}/export?format=xlsx")

    assert csv_export.status_code == 200
    assert xlsx_export.status_code == 413
    assert xlsx_export.json()["error"] == "dataset_export_too_large"


# ---------------------------------------------------------------------------
# Download names
# ---------------------------------------------------------------------------


def test_download_name_uses_only_the_final_safe_segment() -> None:
    assert _download_name("sales.csv", "csv") == "sales.csv"
    assert _download_name("../../etc/passwd.csv", "xlsx") == "passwd.xlsx"
    assert _download_name('sa"les.csv', "csv") == "sales.csv"
    assert _download_name("...", "csv") == "dataset.csv"
    assert _download_name("a" * 300 + ".csv", "csv").endswith(".csv")
    assert len(_download_name("a" * 300 + ".csv", "csv")) <= 125


def test_content_disposition_has_an_ascii_fallback_and_utf8_name() -> None:
    header = _content_disposition("ventes_été.csv")

    assert header.startswith('attachment; filename="ventes__t.csv"')
    assert "filename*=UTF-8''ventes_%C3%A9t%C3%A9.csv" in header
    assert "\r" not in header and "\n" not in header


def test_content_disposition_never_breaks_on_quotes() -> None:
    header = _content_disposition('a"b.csv')

    assert 'filename="a_b.csv"' in header
    assert 'filename="a"b.csv"' not in header


# ---------------------------------------------------------------------------
# Frontend client
# ---------------------------------------------------------------------------


def test_client_downloads_csv_and_reads_the_suggested_filename(tmp_path: Path) -> None:
    test_client, client = _transport_client(_app(tmp_path))
    with test_client:
        with client:
            uploaded = client.upload_dataset("sales.csv", SALES)
            download = client.download_dataset(uploaded.dataset_id, "csv")

    assert isinstance(download, DatasetDownload)
    assert download.dataset_id == uploaded.dataset_id
    assert download.file_format == "csv"
    assert download.filename == "sales.csv"
    assert download.media_type == "text/csv"
    assert download.data == SALES


def test_client_downloads_xlsx_and_validates_its_bytes(tmp_path: Path) -> None:
    test_client, client = _transport_client(_app(tmp_path))
    with test_client:
        with client:
            uploaded = client.upload_dataset("sales.csv", SALES)
            download = client.download_dataset(uploaded.dataset_id, "xlsx")

    assert download.filename == "sales.xlsx"
    assert download.file_format == "xlsx"
    assert download.media_type.startswith(
        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )
    workbook = load_workbook(BytesIO(download.data), read_only=True)
    rows = [list(row) for row in workbook.worksheets[0].iter_rows(values_only=True)]
    assert rows[0] == ["region", "score"]


def test_client_download_maps_a_missing_dataset_to_a_safe_error(
    tmp_path: Path,
) -> None:
    test_client, client = _transport_client(_app(tmp_path))
    with test_client:
        with client:
            with pytest.raises(FrontendError) as excinfo:
                client.download_dataset("0" * 32, "csv")

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 404
    assert excinfo.value.code == "dataset_not_found"


def test_client_download_rejects_invalid_arguments() -> None:
    client = ApiClient("http://backend.test", transport=httpx.MockTransport(lambda r: httpx.Response(200)))
    with client:
        with pytest.raises(ValueError):
            client.download_dataset("", "csv")
        with pytest.raises(ValueError):
            client.download_dataset("a" * 32, "pdf")
        with pytest.raises(ValueError):
            client.download_dataset("a" * 32, "json")


def test_client_download_rejects_an_oversized_response(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"x" * 32,
            headers={
                "content-type": "text/csv",
                "content-disposition": 'attachment; filename="big.csv"',
            },
        )

    monkeypatch.setattr(api_client_module, "MAX_DOWNLOAD_BYTES", 16)
    client = ApiClient("http://backend.test", transport=httpx.MockTransport(handler))
    with client:
        with pytest.raises(FrontendError) as excinfo:
            client.download_dataset("a" * 32, "csv")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE
    assert MAX_DOWNLOAD_BYTES >= 16


def test_client_download_rejects_an_empty_response() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=b"", headers={"content-type": "text/csv"})

    client = ApiClient("http://backend.test", transport=httpx.MockTransport(handler))
    with client:
        with pytest.raises(FrontendError) as excinfo:
            client.download_dataset("a" * 32, "csv")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_client_download_falls_back_to_a_safe_filename() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"a,b\n1,2\n",
            headers={
                "content-type": "text/csv",
                "content-disposition": 'attachment; filename="../../evil.csv"',
            },
        )

    client = ApiClient("http://backend.test", transport=httpx.MockTransport(handler))
    with client:
        download = client.download_dataset("a" * 32, "csv")

    assert download.filename == "evil.csv"
    assert "/" not in download.filename and "\\" not in download.filename


def test_client_download_prefers_the_utf8_filename() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"a,b\n1,2\n",
            headers={
                "content-type": "text/csv",
                "content-disposition": (
                    'attachment; filename="ventes_t_.csv"; '
                    "filename*=UTF-8''ventes_%C3%A9t%C3%A9.csv"
                ),
            },
        )

    client = ApiClient("http://backend.test", transport=httpx.MockTransport(handler))
    with client:
        download = client.download_dataset("a" * 32, "csv")

    assert download.filename == "ventes_été.csv"
