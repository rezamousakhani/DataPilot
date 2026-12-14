"""HTTP contract tests for the dataset quality endpoint.

The endpoint must report what profiling already computes, expose no rows and no
storage paths, and preserve the existing dataset error semantics.
"""

from __future__ import annotations

import inspect
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from datapilot.api.app import create_app
from datapilot.core.settings import Settings
from datapilot.data.session_store import DatasetSessionStore
from datapilot.schemas.quality import DatasetQualityResponse

SALES = b"region,score,note\nnorth,10,ok\nsouth,20,ok\nnorth,10,\nsouth,30,ok\n"


def _app(tmp_path: Path):
    settings = Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
    )
    return create_app(settings)


def _upload(client: TestClient, contents: bytes, name: str = "data.csv") -> str:
    uploaded = client.post(
        "/datasets",
        files={"file": (name, contents, "text/csv")},
    )
    assert uploaded.status_code == 201
    return uploaded.json()["dataset_id"]


def _quality(client: TestClient, dataset_id: str) -> dict:
    response = client.get(f"/datasets/{dataset_id}/quality")
    assert response.status_code == 200
    return response.json()


# ---------------------------------------------------------------------------
# Shape and aggregate facts
# ---------------------------------------------------------------------------


def test_quality_reports_counts_and_the_missing_summary(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        body = _quality(client, dataset_id)

    assert body["dataset_id"] == dataset_id
    assert (body["row_count"], body["column_count"]) == (4, 3)
    # 4 rows x 3 columns, exactly one empty cell in "note".
    assert body["missing"] == {
        "total_cells": 12,
        "missing_cells": 1,
        "missing_percentage": pytest.approx(100 / 12),
        "columns_with_missing": 1,
        "complete_columns": 2,
    }
    assert body["duplicates"] == {
        "duplicate_rows": 0,
        "duplicate_percentage": 0.0,
    }


def test_quality_reports_duplicate_rows(tmp_path: Path) -> None:
    contents = b"a,b\n1,x\n2,y\n1,x\n2,y\n"

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        body = _quality(client, dataset_id)

    assert body["duplicates"]["duplicate_rows"] == 2
    assert body["duplicates"]["duplicate_percentage"] == pytest.approx(50.0)


def test_quality_reports_numeric_statistics_and_outliers(tmp_path: Path) -> None:
    contents = b"value\n1\n2\n3\n100\n"

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        column = _quality(client, dataset_id)["columns"][0]

    assert column["data_type"] == "integer"
    assert column["numeric_statistics"]["min"] == 1
    assert column["numeric_statistics"]["max"] == 100
    assert column["numeric_statistics"]["median"] == pytest.approx(2.5)
    assert column["categorical_statistics"] is None
    # 100 is beyond the upper IQR bound (Q3 + 1.5 * IQR = 65.5), so exactly one
    # outlier is reported.
    assert column["outlier_summary"]["count"] == 1
    assert column["outlier_summary"]["upper_bound"] == pytest.approx(65.5)


def test_quality_reports_categorical_statistics_for_text_columns(
    tmp_path: Path,
) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        body = _quality(client, dataset_id)

    region = next(column for column in body["columns"] if column["name"] == "region")
    assert region["data_type"] == "string"
    assert region["numeric_statistics"] is None
    assert region["outlier_summary"] is None
    assert region["categorical_statistics"]["unique_count"] == 2
    assert {"value": "north", "count": 2} in (
        region["categorical_statistics"]["most_frequent_values"]
    )


def test_quality_keeps_column_order(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        body = _quality(client, dataset_id)

    assert [column["name"] for column in body["columns"]] == [
        "region",
        "score",
        "note",
    ]


# ---------------------------------------------------------------------------
# Correlation
# ---------------------------------------------------------------------------


def test_quality_reports_a_correlation_matrix_for_two_numeric_columns(
    tmp_path: Path,
) -> None:
    contents = b"x,y\n1,2\n2,4\n3,6\n"

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        correlation = _quality(client, dataset_id)["correlation"]

    assert correlation["available"] is True
    assert correlation["truncated"] is False
    assert correlation["columns"] == ["x", "y"]
    assert correlation["matrix"]["x"]["y"] == pytest.approx(1.0)
    assert correlation["matrix"]["x"]["y"] == pytest.approx(
        correlation["matrix"]["y"]["x"]
    )
    assert correlation["matrix"]["x"]["x"] == pytest.approx(1.0)


def test_quality_warns_when_correlation_needs_two_numeric_columns(
    tmp_path: Path,
) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        body = _quality(client, dataset_id)

    assert body["correlation"]["available"] is False
    assert body["correlation"]["matrix"] == {}
    codes = [warning["code"] for warning in body["warnings"]]
    assert "correlation_unavailable" in codes


def test_quality_bounds_the_correlation_matrix(tmp_path: Path) -> None:
    names = [f"c{index}" for index in range(21)]
    rows = [
        ",".join(names),
        *(
            ",".join(str(row + column) for column in range(21))
            for row in range(4)
        ),
    ]
    contents = ("\n".join(rows) + "\n").encode()

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        correlation = _quality(client, dataset_id)["correlation"]

    assert correlation["truncated"] is True
    assert len(correlation["columns"]) == 20
    assert set(correlation["matrix"]) == set(correlation["columns"])
    for row in correlation["matrix"].values():
        assert set(row) == set(correlation["columns"])


def _wide_csv(numeric_columns: int) -> bytes:
    names = [f"c{index}" for index in range(numeric_columns)]
    rows = [
        ",".join(names),
        *(
            ",".join(str(row + column) for column in range(numeric_columns))
            for row in range(4)
        ),
    ]
    return ("\n".join(rows) + "\n").encode()


def test_quality_limits_correlation_before_it_is_computed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound must reach ``corr`` itself, not just the rendered response."""

    shapes: list[tuple[int, int]] = []
    original = pd.DataFrame.corr

    def spy(self, *args, **kwargs):
        shapes.append(self.shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "corr", spy)

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, _wide_csv(21))
        body = _quality(client, dataset_id)

    assert len(body["correlation"]["columns"]) == 20
    # 21 numeric columns exist, but the matrix was computed over only 20.
    assert shapes == [(4, 20)]


def test_quality_selects_correlation_columns_deterministically(
    tmp_path: Path,
) -> None:
    expected = [f"c{index}" for index in range(20)]

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, _wide_csv(25))
        first = _quality(client, dataset_id)["correlation"]
        second = _quality(client, dataset_id)["correlation"]

    # Dataset column order, first twenty columns, identical on every request.
    assert first["columns"] == expected
    assert second["columns"] == expected
    assert first["matrix"] == second["matrix"]


def test_quality_truncation_flag_matches_the_dataset(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        at_limit = _quality(client, _upload(client, _wide_csv(20)))["correlation"]
        over_limit = _quality(client, _upload(client, _wide_csv(21)))["correlation"]
        below_limit = _quality(client, _upload(client, _wide_csv(2)))["correlation"]

    # Exactly at the bound nothing was dropped, so the matrix is complete.
    assert at_limit["truncated"] is False
    assert len(at_limit["columns"]) == 20
    assert over_limit["truncated"] is True
    assert below_limit["truncated"] is False
    assert len(below_limit["columns"]) == 2


def test_profile_still_correlates_every_numeric_column(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optional limit is omitted by /profile, so nothing may be dropped."""

    shapes: list[tuple[int, int]] = []
    original = pd.DataFrame.corr

    def spy(self, *args, **kwargs):
        shapes.append(self.shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "corr", spy)

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, _wide_csv(21))
        profile = client.get(f"/datasets/{dataset_id}/profile").json()

    assert shapes == [(4, 21)]
    assert len(profile["correlation_matrix"]) == 21


# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------


def test_quality_flags_a_fully_missing_column(tmp_path: Path) -> None:
    contents = b"a,empty,b\n1,,x\n1,,x\n2,,y\n"

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        body = _quality(client, dataset_id)

    empty = next(column for column in body["columns"] if column["name"] == "empty")
    assert empty["missing_count"] == 3
    assert empty["missing_percentage"] == pytest.approx(100.0)
    assert {
        "code": "fully_missing_column",
        "column": "empty",
    }.items() <= next(
        warning
        for warning in body["warnings"]
        if warning["code"] == "fully_missing_column"
    ).items()


def test_quality_flags_a_constant_numeric_column(tmp_path: Path) -> None:
    contents = b"fixed,other\n5,1\n5,2\n5,3\n"

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        body = _quality(client, dataset_id)

    flagged = [
        warning
        for warning in body["warnings"]
        if warning["code"] == "constant_numeric_column"
    ]
    assert [warning["column"] for warning in flagged] == ["fixed"]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def test_quality_returns_not_found_for_an_unknown_dataset(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/datasets/" + "0" * 32 + "/quality")

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


def test_quality_returns_not_found_for_an_expired_dataset(tmp_path: Path) -> None:
    app = _app(tmp_path)
    with TestClient(app) as client:
        dataset_id = _upload(client, SALES)
        # Swap in a store whose clock is past the one-hour session TTL.
        app.state.dataset_store = DatasetSessionStore(
            app.state.settings,
            clock=lambda: datetime.now(timezone.utc) + timedelta(days=2),
        )
        response = client.get(f"/datasets/{dataset_id}/quality")

    assert response.status_code == 404
    assert response.json()["error"] == "dataset_not_found"


def test_quality_rejects_an_invalid_session_identifier(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        response = client.get("/datasets/not-a-session/quality")

    assert response.status_code in (400, 404)
    assert response.json()["error"] in {"invalid_session_id", "dataset_not_found"}


# ---------------------------------------------------------------------------
# Contract, safety, and regression
# ---------------------------------------------------------------------------


def test_quality_response_matches_the_declared_schema(tmp_path: Path) -> None:
    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        body = _quality(client, dataset_id)

    parsed = DatasetQualityResponse.model_validate(body)
    assert parsed.dataset_id == dataset_id
    # The contract is closed: an unexpected field cannot be smuggled in.
    with pytest.raises(ValidationError):
        DatasetQualityResponse.model_validate({**body, "rows": []})


def test_quality_never_returns_rows_or_storage_paths(tmp_path: Path) -> None:
    # Eight distinct values: the top-five list cannot include every one of them,
    # so a rare value that leaks would mean a row had been returned.
    rows = ["label"] + [f"value{index}" for index in range(8)]
    contents = ("\n".join(rows) + "\n").encode()

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, contents)
        response = client.get(f"/datasets/{dataset_id}/quality")

    assert response.status_code == 200
    body = response.json()
    assert "rows" not in body
    assert all("rows" not in column for column in body["columns"])
    # The top-five list does surface aggregated values, so "value0" is expected;
    # "value7" is outside that list and must not appear unless a row leaked.
    assert "value0" in response.text
    assert "value7" not in response.text
    assert str(tmp_path) not in response.text
    assert "sessions" not in response.text


def test_quality_numbers_agree_with_the_profile_endpoint(tmp_path: Path) -> None:
    """Quality must project the profile, never recompute it differently."""

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)
        quality = _quality(client, dataset_id)
        profile = client.get(f"/datasets/{dataset_id}/profile").json()

    assert quality["row_count"] == profile["row_count"]
    assert quality["column_count"] == profile["column_count"]
    assert quality["duplicates"]["duplicate_rows"] == profile["duplicate_row_count"]
    assert quality["correlation"]["matrix"] == profile["correlation_matrix"]
    by_name = {column["name"]: column for column in profile["columns"]}
    for column in quality["columns"]:
        source = by_name[column["name"]]
        assert column["missing_count"] == source["missing_count"]
        assert column["data_type"] == source["data_type"]
        assert column["numeric_statistics"] == source["numeric_statistics"]
        assert column["outlier_summary"] == source["outlier_summary"]


def test_existing_dataset_endpoints_still_work(tmp_path: Path) -> None:
    """Regression: adding quality must not disturb the neighbouring routes."""

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)

        assert client.get(f"/datasets/{dataset_id}").status_code == 200
        assert client.get(f"/datasets/{dataset_id}/schema").status_code == 200
        assert client.get(f"/datasets/{dataset_id}/profile").status_code == 200
        preview = client.get(f"/datasets/{dataset_id}/preview?limit=1")
        assert preview.status_code == 200
        assert preview.json()["returned_rows"] == 1
        assert client.get(f"/datasets/{dataset_id}/quality").status_code == 200
        assert client.delete(f"/datasets/{dataset_id}").status_code == 204
        assert client.get(f"/datasets/{dataset_id}/quality").status_code == 404


def test_quality_handler_runs_off_the_event_loop() -> None:
    """A sync handler lets FastAPI run profiling in its threadpool."""

    from datapilot.api.routes.datasets import get_dataset_quality

    assert not inspect.iscoroutinefunction(get_dataset_quality)


def test_concurrent_quality_requests_are_deterministic(tmp_path: Path) -> None:
    from concurrent.futures import ThreadPoolExecutor

    with TestClient(_app(tmp_path)) as client:
        dataset_id = _upload(client, SALES)

        def fetch(_index: int) -> dict:
            response = client.get(f"/datasets/{dataset_id}/quality")
            assert response.status_code == 200
            return response.json()

        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(fetch, range(8)))

    assert all(result == results[0] for result in results)
