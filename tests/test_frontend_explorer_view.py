"""Data Explorer view: rendering, state handling, and failure surfaces.

The view is driven through Streamlit's real ``AppTest`` harness so the tests
exercise the same code path a user does, and the API client is replaced with a
stand-in that records the exact calls the view made.
"""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import (
    PREVIEW_DEFAULT_LIMIT,
    DatasetColumn,
    DatasetColumnSchema,
    DatasetMetadata,
    DatasetPreview,
    DatasetSchema,
)
from frontend.errors import ErrorKind, FrontendError
from frontend.views import explorer

DATASET_ID = "a" * 32

SCRIPT = (
    "from frontend.state import initialize_state\n"
    "initialize_state()\n"
    "from frontend.views import explorer\n"
    "explorer.render()\n"
)


def _metadata(row_count: int = 3) -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=DATASET_ID,
        filename="sales.csv",
        file_type="csv",
        row_count=row_count,
        column_count=2,
        columns=(
            DatasetColumn(name="region", data_type="object"),
            DatasetColumn(name="amount", data_type="float64"),
        ),
        created_at="2026-12-11T17:00:00+00:00",
        expires_at="2026-12-11T18:00:00+00:00",
    )


def _preview(rows: tuple[dict[str, Any], ...] | None = None) -> DatasetPreview:
    if rows is None:
        rows = (
            {"region": "north", "amount": 10.5},
            {"region": "south", "amount": 5.0},
        )
    return DatasetPreview(
        dataset_id=DATASET_ID,
        columns=("region", "amount"),
        rows=rows,
        returned_rows=len(rows),
    )


def _schema() -> DatasetSchema:
    return DatasetSchema(
        dataset_id=DATASET_ID,
        row_count=3,
        columns=(
            DatasetColumnSchema(name="region", kind="string"),
            DatasetColumnSchema(name="amount", kind="numeric"),
        ),
    )


class _FakeClient:
    """Records the explorer calls; optionally raises on either of them."""

    def __init__(
        self,
        *,
        preview: DatasetPreview | None = None,
        schema: DatasetSchema | None = None,
        preview_error: FrontendError | None = None,
        schema_error: FrontendError | None = None,
    ) -> None:
        self._preview = preview or _preview()
        self._schema = schema or _schema()
        self._preview_error = preview_error
        self._schema_error = schema_error
        self.preview_calls: list[tuple[str, int]] = []
        self.schema_calls: list[str] = []
        self.closed = False

    def __enter__(self) -> "_FakeClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed = True

    def get_preview(self, dataset_id: str, *, limit: int) -> DatasetPreview:
        self.preview_calls.append((dataset_id, limit))
        if self._preview_error is not None:
            raise self._preview_error
        return self._preview

    def get_schema(self, dataset_id: str) -> DatasetSchema:
        self.schema_calls.append(dataset_id)
        if self._schema_error is not None:
            raise self._schema_error
        return self._schema


def _render(client: _FakeClient, monkeypatch: pytest.MonkeyPatch) -> AppTest:
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)
    return AppTest.from_string(SCRIPT).run()


def _with_dataset(app: AppTest, metadata: DatasetMetadata | None = None) -> AppTest:
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = metadata or _metadata()
    return app


# ---------------------------------------------------------------------------
# Successful rendering
# ---------------------------------------------------------------------------


def test_renders_summary_schema_and_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    assert app.title[0].value == "Data Explorer"
    assert [subheader.value for subheader in app.subheader] == [
        "sales.csv",
        "Schema",
        "Preview",
    ]

    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics == {"Rows": "3", "Columns": "2", "Format": "CSV"}

    # Both backend calls happened, once each, for the active dataset.
    assert client.preview_calls == [(DATASET_ID, PREVIEW_DEFAULT_LIMIT)]
    assert client.schema_calls == [DATASET_ID]
    assert client.closed is True

    # Two tables: the schema and the preview.
    assert len(app.dataframe) == 2


def test_preview_table_uses_backend_columns_and_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    rows = app.dataframe[1].value.to_dict(orient="records")

    assert [list(row.keys()) for row in rows] == [
        ["region", "amount"],
        ["region", "amount"],
    ]
    assert rows[0]["region"] == "north"
    assert rows[1]["amount"] == 5.0


def test_preview_caption_reports_a_partial_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two rows returned out of 5000: the caption must not claim completeness.
    client = _FakeClient(preview=_preview())
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT), _metadata(row_count=5000)).run()

    captions = [caption.value for caption in app.caption]
    assert any("first 2" in text and "5,000" in text for text in captions), captions


def test_preview_caption_reports_a_complete_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(preview=_preview())
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT), _metadata(row_count=2)).run()

    captions = [caption.value for caption in app.caption]
    assert any("all 2 rows" in text for text in captions), captions


def test_schema_kinds_are_labelled_for_display(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    rows = app.dataframe[0].value.to_dict(orient="records")

    assert rows == [
        {"Column": "region", "Kind": "Text"},
        {"Column": "amount", "Kind": "Numeric"},
    ]


def test_limit_selector_drives_the_requested_row_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()
    assert app.selectbox[0].value == PREVIEW_DEFAULT_LIMIT

    app.selectbox[0].set_value(100).run()

    assert client.preview_calls[-1] == (DATASET_ID, 100)
    assert app.selectbox[0].value == 100


# ---------------------------------------------------------------------------
# Empty and missing states
# ---------------------------------------------------------------------------


def test_missing_dataset_renders_the_empty_state_without_calling_the_api(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = AppTest.from_string(SCRIPT).run()

    assert list(app.exception) == []
    assert app.title[0].value == "Data Explorer"
    assert any("No dataset is active" in info.value for info in app.info)
    assert client.preview_calls == []
    assert client.schema_calls == []
    assert len(app.dataframe) == 0


def test_dataset_id_without_metadata_renders_the_empty_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = AppTest.from_string(SCRIPT)
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.run()

    assert any("No dataset is active" in info.value for info in app.info)
    assert client.preview_calls == []


def test_dataset_with_no_rows_renders_an_empty_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(preview=_preview(rows=()))
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    assert any("no rows to preview" in info.value for info in app.info)
    # Only the schema table is rendered; there is no empty preview grid.
    assert len(app.dataframe) == 1


def test_dataset_with_no_columns_renders_an_empty_preview(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    empty = DatasetPreview(
        dataset_id=DATASET_ID, columns=(), rows=(), returned_rows=0
    )
    client = _FakeClient(preview=empty)
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    assert any("no columns" in info.value for info in app.info)


# ---------------------------------------------------------------------------
# API failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (
            FrontendError(ErrorKind.HTTP, status_code=404, code="dataset_not_found"),
            "no longer available",
        ),
        (
            FrontendError(ErrorKind.HTTP, status_code=500, code="dataset_storage_error"),
            "could not store",
        ),
        (FrontendError(ErrorKind.UNAVAILABLE), "not reachable"),
        (FrontendError(ErrorKind.TIMEOUT), "did not respond in time"),
        (FrontendError(ErrorKind.INVALID_RESPONSE), "cannot read"),
    ],
)
def test_preview_failures_show_a_safe_message(
    monkeypatch: pytest.MonkeyPatch,
    error: FrontendError,
    expected: str,
) -> None:
    client = _FakeClient(preview_error=error)
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    messages = [item.value for item in app.error]
    assert any(expected in message for message in messages), messages
    # A failure must not leave a half-rendered page behind.
    assert len(app.dataframe) == 0


def test_schema_failure_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(
        schema_error=FrontendError(
            ErrorKind.HTTP, status_code=404, code="dataset_not_found"
        )
    )
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert list(app.exception) == []
    assert any("no longer available" in item.value for item in app.error)
    assert len(app.dataframe) == 0


def test_failure_message_never_leaks_internal_detail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A raw exception string must not reach the rendered page."""

    client = _FakeClient(
        preview_error=FrontendError(
            ErrorKind.INVALID_RESPONSE,
            detail="preview row has a column that was not declared",
        )
    )
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    rendered = " ".join(item.value for item in app.error)
    assert "not declared" not in rendered
    assert "Traceback" not in rendered


def test_client_is_closed_even_when_the_request_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient(preview_error=FrontendError(ErrorKind.UNAVAILABLE))
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert client.closed is True


# ---------------------------------------------------------------------------
# Boundaries
# ---------------------------------------------------------------------------


def test_view_never_reads_the_dataset_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the two documented endpoints may be called."""

    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    _with_dataset(AppTest.from_string(SCRIPT)).run()

    assert client.preview_calls == [(DATASET_ID, PREVIEW_DEFAULT_LIMIT)]
    assert client.schema_calls == [DATASET_ID]


def test_limit_options_stay_inside_the_endpoint_range() -> None:
    from frontend.api_client import PREVIEW_MAX_LIMIT, PREVIEW_MIN_LIMIT

    assert explorer.PREVIEW_LIMIT_OPTIONS
    for option in explorer.PREVIEW_LIMIT_OPTIONS:
        assert PREVIEW_MIN_LIMIT <= option <= PREVIEW_MAX_LIMIT


def test_explorer_limit_default_matches_the_client_default() -> None:
    """The widget default and the client default must not drift apart."""

    assert state_module.DEFAULTS[state_module.EXPLORER_LIMIT] == PREVIEW_DEFAULT_LIMIT


def test_explorer_limit_is_not_cleared_with_the_dataset() -> None:
    """The selector is a widget key: clearing it would raise after instantiation."""

    assert state_module.EXPLORER_LIMIT not in state_module.ACTIVE_DATASET_KEYS


def test_the_explorer_points_to_the_prepare_page(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _FakeClient()
    monkeypatch.setattr(explorer, "ApiClient", lambda: client)

    app = _with_dataset(AppTest.from_string(SCRIPT)).run()

    captions = [caption.value for caption in app.caption]
    assert any("Prepare page" in text for text in captions), captions
