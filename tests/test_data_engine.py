"""Ingestion, profiling, and temporary dataset session behavior."""

from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from io import BytesIO
from pathlib import Path

from openpyxl import Workbook
import pytest

from datapilot.core.errors import (
    DatasetNotFoundError,
    DatasetStorageError,
    InvalidDatasetError,
    InvalidSessionIdError,
    UnsupportedDatasetError,
    UploadTooLargeError,
)
from datapilot.core.settings import Settings
from datapilot.data.ingestion import read_dataset
from datapilot.data.profiling import profile_dataset
from datapilot.data.session_store import DatasetSessionStore

CSV_CONTENT = (
    b"score,group,event_date,optional,paired\n"
    b"-100,alpha,2024-01-01,,-200\n"
    b"1,beta,2024-01-02,yes,2\n"
    b"2,beta,2024-01-03,yes,4\n"
    b"2,beta,2024-01-03,yes,4\n"
    b"3,beta,2024-01-04,yes,6\n"
    b"100,alpha,2024-01-05,yes,200\n"
)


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


def test_csv_ingestion_mangles_duplicate_headers_deterministically(
    tmp_path: Path,
) -> None:
    path = tmp_path / "duplicate.csv"
    path.write_text("name,name,name.1\none,two,three\n", encoding="utf-8")

    frame = read_dataset(path)

    assert list(frame.columns) == ["name", "name.1", "name.1.1"]
    assert frame.iloc[0].tolist() == ["one", "two", "three"]


def test_xlsx_ingestion_reads_values_without_evaluating_formulas(
    tmp_path: Path,
) -> None:
    path = tmp_path / "values.xlsx"
    path.write_bytes(_xlsx_bytes([["value", "formula"], [3, "=1+2"]]))

    frame = read_dataset(path)

    assert frame.loc[0, "value"] == 3
    assert frame.loc[0, "formula"] is None


@pytest.mark.parametrize(
    ("name", "content", "error"),
    [
        ("empty.csv", b"", InvalidDatasetError),
        ("header.csv", b"a,b\n", InvalidDatasetError),
        ("malformed.csv", b"a,b\n1,2\n3\n", InvalidDatasetError),
        ("invalid.csv", b"a\n\xff\n", InvalidDatasetError),
        ("unknown.json", b'{"a": 1}', UnsupportedDatasetError),
        ("old.xls", b"legacy", UnsupportedDatasetError),
        ("fake.xlsx", b"a,b\n1,2\n", InvalidDatasetError),
    ],
)
def test_invalid_or_unsupported_uploads_are_rejected(
    tmp_path: Path,
    name: str,
    content: bytes,
    error: type[Exception],
) -> None:
    path = tmp_path / name
    path.write_bytes(content)

    with pytest.raises(error):
        read_dataset(path)


def test_profile_contains_missing_numeric_category_date_duplicate_and_outlier_stats(
) -> None:
    import pandas as pd

    result = profile_dataset(pd.read_csv(BytesIO(CSV_CONTENT)))
    by_name = {column["name"]: column for column in result["columns"]}

    assert (result["row_count"], result["column_count"]) == (6, 5)
    assert result["duplicate_row_count"] == 1
    assert by_name["optional"]["missing_count"] == 1
    assert by_name["optional"]["missing_percentage"] == pytest.approx(100 / 6)
    assert by_name["score"]["numeric_statistics"] == {
        "min": -100,
        "max": 100,
        "mean": pytest.approx(4 / 3),
        "median": pytest.approx(2),
        "standard_deviation": pytest.approx(63.257147),
    }
    assert by_name["group"]["categorical_statistics"]["unique_count"] == 2
    assert by_name["group"]["categorical_statistics"]["most_frequent_values"][0] == {
        "value": "beta",
        "count": 4,
    }
    assert by_name["event_date"]["date_detected"] is True
    assert by_name["score"]["outlier_summary"]["count"] == 2
    assert result["correlation_matrix"]["score"]["paired"] == pytest.approx(1.0)


def test_profile_dataset_bounds_correlation_before_computing_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The optional limit must reach ``corr`` itself, not just the result."""

    import pandas as pd

    frame = pd.DataFrame(
        {f"c{index}": [row + index for row in range(4)] for index in range(5)}
    )
    shapes: list[tuple[int, int]] = []
    original = pd.DataFrame.corr

    def spy(self, *args, **kwargs):
        shapes.append(self.shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "corr", spy)

    result = profile_dataset(frame, max_correlation_columns=3)

    assert shapes == [(4, 3)]
    assert list(result["correlation_matrix"]) == ["c0", "c1", "c2"]
    for row in result["correlation_matrix"].values():
        assert list(row) == ["c0", "c1", "c2"]


def test_profile_dataset_correlates_every_numeric_column_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Omitting the argument keeps the historical, unbounded behaviour."""

    import pandas as pd

    frame = pd.DataFrame(
        {f"c{index}": [row + index for row in range(4)] for index in range(5)}
    )
    shapes: list[tuple[int, int]] = []
    original = pd.DataFrame.corr

    def spy(self, *args, **kwargs):
        shapes.append(self.shape)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(pd.DataFrame, "corr", spy)

    result = profile_dataset(frame)

    assert shapes == [(4, 5)]
    assert len(result["correlation_matrix"]) == 5


def test_session_storage_isolated_and_concurrent_reads_are_safe(tmp_path: Path) -> None:
    store = DatasetSessionStore(_settings(tmp_path))
    first = store.create_dataset("../../first.csv", BytesIO(CSV_CONTENT))
    second = store.create_dataset("second.csv", BytesIO(b"other\nvalue\n"))

    assert first.dataset_id != second.dataset_id
    assert len(store.load_dataset(first.dataset_id)) == 6
    assert store.load_dataset(second.dataset_id).iloc[0, 0] == "value"
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(
            executor.map(
                lambda _index: len(store.load_dataset(first.dataset_id)),
                range(8),
            )
        )
    assert results == [6] * 8


def test_a_stored_dataset_must_match_its_metadata(tmp_path: Path) -> None:
    store = DatasetSessionStore(_settings(tmp_path))
    session = store.create_dataset("data.csv", BytesIO(CSV_CONTENT))
    dataset_path = tmp_path / "sessions" / session.dataset_id / "dataset.csv"
    assert len(store.load_dataset(session.dataset_id)) == 6

    # The file is still readable, but it no longer describes the row count the
    # metadata advertises. Serving it would make every endpoint disagree with
    # GET /datasets/{id}.
    dataset_path.write_bytes(
        b"score,group,event_date,optional,paired\n"
        b"1,alpha,2024-01-01,,2\n"
    )

    with pytest.raises(DatasetStorageError, match="does not match its metadata"):
        store.load_dataset(session.dataset_id)


def test_session_expiration_cleanup_is_confined_to_managed_storage(
    tmp_path: Path,
) -> None:
    now = [datetime(2026, 1, 1, tzinfo=UTC)]
    store = DatasetSessionStore(
        _settings(tmp_path, dataset_session_ttl_seconds=1),
        clock=lambda: now[0],
    )
    session = store.create_dataset("valid.csv", BytesIO(CSV_CONTENT))
    outside = tmp_path / "outside"
    outside.mkdir()
    outside_file = outside / "keep.txt"
    outside_file.write_text("keep", encoding="utf-8")

    link_path = store._root / ("a" * 32)
    try:
        link_path.symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("This Windows environment does not permit directory symlinks.")

    now[0] += timedelta(seconds=2)
    assert store.cleanup_expired() == 1
    assert outside_file.read_text(encoding="utf-8") == "keep"
    with pytest.raises(DatasetNotFoundError):
        store.get_metadata(session.dataset_id)


def test_invalid_and_missing_session_ids_are_rejected(tmp_path: Path) -> None:
    store = DatasetSessionStore(_settings(tmp_path))

    with pytest.raises(InvalidSessionIdError):
        store.get_metadata("../../etc/passwd")
    with pytest.raises(DatasetNotFoundError):
        store.get_metadata("0" * 32)


def test_upload_size_limit_is_enforced(tmp_path: Path) -> None:
    store = DatasetSessionStore(
        _settings(tmp_path, max_upload_size_bytes=8),
    )

    with pytest.raises(UploadTooLargeError):
        store.create_dataset("too-large.csv", BytesIO(CSV_CONTENT))

    assert list((tmp_path / "sessions").iterdir()) == []


def test_session_ttl_is_read_from_the_configured_settings_field(
    tmp_path: Path,
) -> None:
    """Regression: the store must read ``dataset_session_ttl_seconds``.

    A reference to a non-existent ``session_ttl_seconds`` attribute would raise
    ``AttributeError`` here instead of producing an expiry timestamp.
    """

    store = DatasetSessionStore(_settings(tmp_path, dataset_session_ttl_seconds=120))

    session = store.create_dataset("valid.csv", BytesIO(CSV_CONTENT))

    assert session.expires_at - session.created_at == timedelta(seconds=120)


def test_session_ttl_defaults_to_one_hour(tmp_path: Path) -> None:
    store = DatasetSessionStore(_settings(tmp_path))

    session = store.create_dataset("valid.csv", BytesIO(CSV_CONTENT))

    assert session.expires_at - session.created_at == timedelta(hours=1)


def test_empty_upload_is_a_client_error_not_a_storage_error(tmp_path: Path) -> None:
    """Regression: an empty upload is a 400-class validation failure."""

    store = DatasetSessionStore(_settings(tmp_path))

    with pytest.raises(InvalidDatasetError) as excinfo:
        store.create_dataset("empty.csv", BytesIO(b""))

    assert not isinstance(excinfo.value, DatasetStorageError)
    assert excinfo.value.status_code == 400
    assert list(store._root.iterdir()) == []


def test_whitespace_only_upload_is_rejected_as_invalid(tmp_path: Path) -> None:
    store = DatasetSessionStore(_settings(tmp_path))

    with pytest.raises(InvalidDatasetError):
        store.create_dataset("blank.csv", BytesIO(b"\n\n\n"))

    assert list(store._root.iterdir()) == []
