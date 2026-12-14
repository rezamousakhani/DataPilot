"""HTTP contract tests for the preparation preview endpoint.

Preview must describe what a plan would do without persisting, mutating, or
leaking anything. These tests exercise the real store and the real preparation
engine through the API.
"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from openpyxl import Workbook

from datapilot.api.app import create_app
from datapilot.core.settings import Settings
from datapilot.data.session_store import DatasetSessionStore
from datapilot.preparation import PreparationPlan, plan_hash

SALES = b"region,score,note\nnorth,10,ok\nsouth,20,ok\nnorth,10,\nsouth,30,ok\n"


def _app(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
    )
    return create_app(settings)


def _upload(client: TestClient, contents: bytes, name: str = "data.csv") -> str:
    uploaded = client.post("/datasets", files={"file": (name, contents, "text/csv")})
    assert uploaded.status_code == 201
    return uploaded.json()["dataset_id"]


def _preview(client: TestClient, dataset_id: str, plan: dict, **params):
    return client.post(
        f"/datasets/{dataset_id}/preparations/preview",
        json=plan,
        params=params or None,
    )


def _sessions(tmp_path: Path) -> list[str]:
    root = tmp_path / "sessions"
    return sorted(path.name for path in root.iterdir()) if root.exists() else []


# ---------------------------------------------------------------------------
# Successful preview
# ---------------------------------------------------------------------------


def test_preview_reports_the_full_result_contract(tmp_path: Path) -> None:
    plan = {
        "version": 1,
        "operations": [
            {"kind": "drop_duplicates", "columns": ["region", "score"]},
            {"kind": "drop_columns", "columns": ["note"]},
        ],
    }

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = _preview(client, dataset_id, plan)

    assert response.status_code == 200
    body = response.json()
    assert body["dataset_id"] == dataset_id
    assert body["plan_hash"] == plan_hash(PreparationPlan.model_validate(plan))
    assert body["source"] == {"row_count": 4, "column_count": 3}
    assert body["result"] == {"row_count": 3, "column_count": 2}
    assert body["columns"] == [
        {"name": "region", "kind": "string"},
        {"name": "score", "kind": "numeric"},
    ]
    assert body["rows"] == [
        {"region": "north", "score": 10},
        {"region": "south", "score": 20},
        {"region": "south", "score": 30},
    ]
    assert body["returned_rows"] == 3
    assert body["truncated"] is False
    assert [effect["kind"] for effect in body["effects"]] == [
        "drop_duplicates",
        "drop_columns",
    ]
    assert body["effects"][0]["rows_before"] == 4
    assert body["effects"][0]["rows_after"] == 3
    assert body["effects"][1]["columns_before"] == ["region", "score", "note"]
    assert body["effects"][1]["columns_after"] == ["region", "score"]
    assert body["warnings"] == []


@pytest.mark.parametrize(
    ("operations", "expected_rows", "expected_columns"),
    [
        (
            [{"kind": "drop_duplicates", "columns": ["region", "score"]}],
            [
                {"region": "north", "score": 10, "note": "ok"},
                {"region": "south", "score": 20, "note": "ok"},
                {"region": "south", "score": 30, "note": "ok"},
            ],
            ["region", "score", "note"],
        ),
        (
            [
                {
                    "kind": "filter_rows",
                    "column": "score",
                    "operator": "gte",
                    "value": 20,
                }
            ],
            [
                {"region": "south", "score": 20, "note": "ok"},
                {"region": "south", "score": 30, "note": "ok"},
            ],
            ["region", "score", "note"],
        ),
        (
            [
                {"kind": "rename_column", "column": "score", "new_name": "points"},
                {"kind": "drop_columns", "columns": ["note"]},
            ],
            [
                {"region": "north", "points": 10},
                {"region": "south", "points": 20},
                {"region": "north", "points": 10},
                {"region": "south", "points": 30},
            ],
            ["region", "points"],
        ),
        (
            [{"kind": "fill_missing", "column": "note", "value": "unknown"}],
            [
                {"region": "north", "score": 10, "note": "ok"},
                {"region": "south", "score": 20, "note": "ok"},
                {"region": "north", "score": 10, "note": "unknown"},
                {"region": "south", "score": 30, "note": "ok"},
            ],
            ["region", "score", "note"],
        ),
        (
            [{"kind": "trim_text", "columns": ["region"]}],
            [
                {"region": "north", "score": 10, "note": "ok"},
                {"region": "south", "score": 20, "note": "ok"},
                {"region": "north", "score": 10, "note": None},
                {"region": "south", "score": 30, "note": "ok"},
            ],
            ["region", "score", "note"],
        ),
    ],
)
def test_preview_supports_representative_operations(
    tmp_path: Path,
    operations: list[dict],
    expected_rows: list[dict],
    expected_columns: list[str],
) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        body = _preview(
            client, dataset_id, {"operations": operations}
        ).json()

    assert body["rows"] == expected_rows
    assert [column["name"] for column in body["columns"]] == expected_columns


# ---------------------------------------------------------------------------
# Read-only guarantees
# ---------------------------------------------------------------------------


def test_preview_does_not_persist_a_dataset(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        before = _sessions(tmp_path)

        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_columns", "columns": ["note"]}]},
        )
        after = _sessions(tmp_path)

    assert response.status_code == 200
    # Preview may not create a derived session or a derived dataset id.
    assert before == after == [dataset_id]


def test_preview_does_not_mutate_the_source_dataset(tmp_path: Path) -> None:
    plan = {
        "operations": [
            {"kind": "drop_duplicates"},
            {"kind": "drop_columns", "columns": ["note"]},
        ]
    }

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        preview_before = client.get(f"/datasets/{dataset_id}/preview?limit=100").json()
        metadata_before = client.get(f"/datasets/{dataset_id}").json()

        _preview(client, dataset_id, plan)

        preview_after = client.get(f"/datasets/{dataset_id}/preview?limit=100").json()
        metadata_after = client.get(f"/datasets/{dataset_id}").json()

    assert preview_after == preview_before
    assert metadata_after == metadata_before


def test_preview_is_repeatable(tmp_path: Path) -> None:
    plan = {
        "operations": [
            {"kind": "drop_duplicates", "columns": ["region"]},
            {"kind": "drop_columns", "columns": ["note"]},
        ]
    }

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        first = _preview(client, dataset_id, plan).json()
        second = _preview(client, dataset_id, plan).json()

    assert first == second


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_preview_rejects_an_unknown_column(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_columns", "columns": ["absent"]}]},
        )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_preparation_plan"


def test_preview_rejects_a_malformed_plan(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_columns"}]},
        )

    assert response.status_code == 422
    assert response.json()["error"] == "request_validation_failed"


def test_preview_rejects_a_plan_that_empties_the_dataset(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = _preview(
            client,
            dataset_id,
            {
                "operations": [
                    {
                        "kind": "filter_rows",
                        "column": "score",
                        "operator": "gt",
                        "value": 10_000,
                    }
                ]
            },
        )

    assert response.status_code == 400
    assert response.json()["error"] == "invalid_preparation_plan"
    assert "row" in response.json()["message"].lower()


def test_preview_returns_not_found_for_an_unknown_dataset(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = _preview(
            client,
            "0" * 32,
            {"operations": [{"kind": "drop_duplicates"}]},
        )

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


def test_preview_returns_not_found_for_an_expired_dataset(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        dataset_id = _upload(client, SALES)
        app.state.dataset_store = DatasetSessionStore(
            app.state.settings,
            clock=lambda: datetime.now(timezone.utc) + timedelta(days=2),
        )
        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_duplicates"}]},
        )

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


# ---------------------------------------------------------------------------
# Bounds and serialization
# ---------------------------------------------------------------------------


def test_preview_bounds_the_sample(tmp_path: Path) -> None:
    rows = ["value"] + [str(index) for index in range(25)]
    contents = ("\n".join(rows) + "\n").encode()

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)

        default = _preview(
            client, dataset_id, {"operations": [{"kind": "drop_duplicates"}]}
        ).json()
        single = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_duplicates"}]},
            limit=1,
        ).json()

    # The default sample is capped well below the 25 available rows.
    assert default["returned_rows"] == 20
    assert default["truncated"] is True
    assert default["warnings"][0]["code"] == "sample_truncated"
    assert single["returned_rows"] == 1
    assert single["truncated"] is True


@pytest.mark.parametrize("limit", [0, 101])
def test_preview_rejects_an_out_of_range_limit(tmp_path: Path, limit: int) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_duplicates"}]},
            limit=limit,
        )

    assert response.status_code == 422


def _special_workbook() -> bytes:
    """An XLSX with a real datetime dtype, a NaT, and a NaN."""

    workbook = Workbook()
    worksheet = workbook.active
    worksheet.append(["when", "amount"])
    worksheet.append([datetime(2024, 1, 1, 9, 30), 1.5])
    worksheet.append([None, 2.5])
    worksheet.append([datetime(2024, 3, 1), None])
    output = BytesIO()
    workbook.save(output)
    return output.getvalue()


def test_preview_serializes_special_values_safely(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        uploaded = client.post(
            "/datasets",
            files={
                "file": (
                    "special.xlsx",
                    _special_workbook(),
                    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
            },
        )
        assert uploaded.status_code == 201
        dataset_id = uploaded.json()["dataset_id"]
        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_duplicates"}]},
        )

    assert response.status_code == 200
    body = response.json()
    assert body["columns"][0] == {"name": "when", "kind": "datetime"}
    rows = body["rows"]
    # A real timestamp becomes an ISO string, never a Python object repr.
    assert rows[0]["when"] == "2024-01-01T09:30:00"
    # NaT and NaN become null, so the JSON stays valid and lossless.
    assert rows[1]["when"] is None
    assert rows[2]["amount"] is None
    assert "NaN" not in response.text
    assert "NaT" not in response.text
    assert "Timestamp" not in response.text


def test_preview_never_leaks_storage_details(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        response = _preview(
            client,
            dataset_id,
            {"operations": [{"kind": "drop_duplicates"}]},
        )

    assert str(tmp_path) not in response.text
    assert "sessions" not in response.text
    assert ".csv" not in response.text


def test_preview_handler_runs_off_the_event_loop() -> None:
    """A sync handler lets FastAPI run the Pandas work in its threadpool."""

    from datapilot.api.routes.preparations import preview_preparation

    assert not inspect.iscoroutinefunction(preview_preparation)


# ---------------------------------------------------------------------------
# Regression
# ---------------------------------------------------------------------------


def test_neighbouring_endpoints_still_work(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)

        assert client.get(f"/datasets/{dataset_id}").status_code == 200
        assert client.get(f"/datasets/{dataset_id}/schema").status_code == 200
        assert client.get(f"/datasets/{dataset_id}/profile").status_code == 200
        assert client.get(f"/datasets/{dataset_id}/quality").status_code == 200
        assert (
            client.get(f"/datasets/{dataset_id}/preview?limit=2").status_code == 200
        )
        assert (
            client.post(
                f"/datasets/{dataset_id}/analysis",
                json={"operation": "count_rows"},
            ).status_code
            == 200
        )
        assert (
            _preview(
                client,
                dataset_id,
                {"operations": [{"kind": "drop_duplicates"}]},
            ).status_code
            == 200
        )
