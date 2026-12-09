"""HTTP contract tests for dataset sessions."""

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from openpyxl import Workbook

from datapilot.api.app import create_app
from datapilot.core.settings import Settings


def _app(tmp_path: Path, **overrides: object):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )
    return create_app(settings)


def _xlsx_bytes() -> bytes:
    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["product", "quantity"])
    worksheet.append(["pens", 5])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_csv_upload_metadata_preview_profile_and_delete(tmp_path: Path) -> None:
    app = _app(tmp_path)
    contents = b"item,price\npen,2.5\nbook,4.0\n"

    with TestClient(app) as client:
        uploaded = client.post(
            "/datasets",
            files={"file": ("sales.csv", contents, "text/csv")},
        )
        assert uploaded.status_code == 201
        metadata = uploaded.json()
        dataset_id = metadata["dataset_id"]
        assert metadata["row_count"] == 2
        assert metadata["filename"] == "sales.csv"
        assert metadata["file_type"] == "csv"
        assert metadata["columns"] == [
            {"name": "item", "data_type": "str"},
            {"name": "price", "data_type": "float64"},
        ]
        assert client.get(f"/datasets/{dataset_id}").json() == metadata

        preview = client.get(f"/datasets/{dataset_id}/preview?limit=1")
        assert preview.status_code == 200
        assert preview.json()["rows"] == [{"item": "pen", "price": 2.5}]

        profile = client.get(f"/datasets/{dataset_id}/profile")
        assert profile.status_code == 200
        assert profile.json()["row_count"] == 2
        assert profile.json()["columns"][1]["numeric_statistics"]["mean"] == 3.25

        deleted = client.delete(f"/datasets/{dataset_id}")
        assert deleted.status_code == 204
        assert client.get(f"/datasets/{dataset_id}").status_code == 404


def test_xlsx_upload_and_invalid_session_response(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = client.post(
            "/datasets",
            files={
                "file": (
                    "inventory.xlsx",
                    _xlsx_bytes(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert response.status_code == 201
        assert response.json()["row_count"] == 1

        invalid = client.get("/datasets/not-a-session-id")
        assert invalid.status_code == 400
        assert invalid.json() == {
            "error": "invalid_session_id",
            "message": "The dataset session identifier is invalid.",
        }


def test_api_rejects_bad_formats_empty_files_and_size_overruns(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path, max_upload_size_bytes=8)) as client:
        malformed = client.post(
            "/datasets",
            files={"file": ("bad.csv", b"a,b\n1\n", "text/csv")},
        )
        assert malformed.status_code == 400

        empty = client.post(
            "/datasets",
            files={"file": ("empty.csv", b"", "text/csv")},
        )
        assert empty.status_code == 400
        assert empty.json()["error"] == "invalid_dataset"

        unsupported = client.post(
            "/datasets",
            files={"file": ("old.xls", b"legacy", "application/octet-stream")},
        )
        assert unsupported.status_code == 415

        too_large = client.post(
            "/datasets",
            files={"file": ("large.csv", b"column\n123456789\n", "text/csv")},
        )
        assert too_large.status_code == 413
