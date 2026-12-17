"""Upload view workflow and rendering, without a live backend."""

from __future__ import annotations

from typing import Any

import pytest
from streamlit.testing.v1 import AppTest

from frontend import state as state_module
from frontend.api_client import DatasetColumn, DatasetMetadata
from frontend.errors import ErrorKind, FrontendError
from frontend.views import upload

DATASET_ID = "a" * 32


def _metadata(dataset_id: str = DATASET_ID) -> DatasetMetadata:
    return DatasetMetadata(
        dataset_id=dataset_id,
        filename="sales.csv",
        file_type="csv",
        row_count=2,
        column_count=2,
        columns=(
            DatasetColumn(name="region", data_type="string"),
            DatasetColumn(name="amount", data_type="float64"),
        ),
        created_at="2026-12-11T17:00:00+00:00",
        expires_at="2026-12-11T18:00:00+00:00",
    )


class _FakeClient:
    def __init__(
        self,
        *,
        metadata: DatasetMetadata | None = None,
        upload_error: FrontendError | None = None,
        delete_error: FrontendError | None = None,
    ) -> None:
        self._metadata = metadata or _metadata()
        self._upload_error = upload_error
        self._delete_error = delete_error
        self.uploads: list[tuple[str, bytes]] = []
        self.deletes: list[str] = []

    def upload_dataset(self, filename: str, content: bytes) -> DatasetMetadata:
        self.uploads.append((filename, content))
        if self._upload_error is not None:
            raise self._upload_error
        return self._metadata

    def delete_dataset(self, dataset_id: str) -> None:
        self.deletes.append(dataset_id)
        if self._delete_error is not None:
            raise self._delete_error


def _seeded_state() -> dict[str, Any]:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    state_module.set_active_dataset(DATASET_ID, _metadata(), store)
    store[state_module.ANALYSIS_HISTORY].append({"question": "how many rows?"})
    return store


# ---------------------------------------------------------------------------
# Workflow
# ---------------------------------------------------------------------------


def test_upload_stores_the_returned_dataset() -> None:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)
    client = _FakeClient()

    metadata = upload.upload_dataset(client, "sales.csv", b"a,b\n1,2\n", state=store)

    assert metadata.dataset_id == DATASET_ID
    assert store[state_module.DATASET_ID] == DATASET_ID
    assert store[state_module.DATASET_METADATA] is metadata
    assert store[state_module.CONFIRM_DELETE] is False
    assert client.uploads == [("sales.csv", b"a,b\n1,2\n")]


def test_failed_upload_leaves_the_previous_dataset_active() -> None:
    store = _seeded_state()
    previous = store[state_module.DATASET_METADATA]
    error = FrontendError(ErrorKind.HTTP, status_code=413, code="upload_too_large")

    with pytest.raises(FrontendError):
        upload.upload_dataset(
            _FakeClient(upload_error=error), "big.csv", b"x", state=store
        )

    assert store[state_module.DATASET_ID] == DATASET_ID
    assert store[state_module.DATASET_METADATA] is previous


def test_delete_clears_the_active_dataset_but_keeps_history() -> None:
    store = _seeded_state()
    state_module.set_sample_lineage(DATASET_ID, "retail_sales", store)
    client = _FakeClient()

    upload.delete_active_dataset(client, state=store)

    assert client.deletes == [DATASET_ID]
    assert store[state_module.DATASET_ID] is None
    assert store[state_module.DATASET_METADATA] is None
    assert state_module.sample_id_for_lineage(DATASET_ID, store) is None
    assert store[state_module.ANALYSIS_HISTORY] == [{"question": "how many rows?"}]


def test_failed_delete_preserves_the_active_dataset() -> None:
    store = _seeded_state()
    error = FrontendError(ErrorKind.HTTP, status_code=404, code="dataset_not_found")

    with pytest.raises(FrontendError):
        upload.delete_active_dataset(
            _FakeClient(delete_error=error), state=store
        )

    assert store[state_module.DATASET_ID] == DATASET_ID
    assert store[state_module.DATASET_METADATA] is not None


def test_delete_without_an_active_dataset_is_rejected() -> None:
    store: dict[str, Any] = {}
    state_module.initialize_state(store)

    with pytest.raises(ValueError):
        upload.delete_active_dataset(_FakeClient(), state=store)


def test_timestamp_rendering_falls_back_to_the_raw_value() -> None:
    assert upload._display_timestamp("2026-12-11T18:00:00+00:00") == (
        "2026-12-11 18:00 UTC"
    )
    assert upload._display_timestamp("not a timestamp") == "not a timestamp"


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def _render() -> AppTest:
    return AppTest.from_string(
        "from frontend.views import upload\nupload.render()\n"
    ).run()


def test_view_renders_the_upload_form_without_a_dataset() -> None:
    app = _render()

    assert list(app.exception) == []
    assert app.title[0].value == "Dataset"
    assert any("No dataset is active" in info.value for info in app.info)
    assert len(app.file_uploader) == 1


def test_view_renders_the_active_dataset_and_requires_confirmation() -> None:
    app = AppTest.from_string(
        "from frontend.views import upload\nupload.render()\n"
    )
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    app.run()

    assert list(app.exception) == []
    assert any("sales.csv" in success.value for success in app.success)
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics == {"Rows": "2", "Columns": "2", "Format": "CSV"}

    delete = next(button for button in app.button if button.label == "Delete dataset")
    assert delete.disabled is True

    app.checkbox[0].check().run()

    delete = next(button for button in app.button if button.label == "Delete dataset")
    assert delete.disabled is False


class _RecordingClient:
    """A context-managed stand-in that records upload and delete calls."""

    def __init__(self, metadata: DatasetMetadata) -> None:
        self._metadata = metadata
        self.uploads: list[tuple[str, bytes]] = []
        self.deletes: list[str] = []
        self.closed = False

    def __enter__(self) -> "_RecordingClient":
        return self

    def __exit__(self, *_exc_info: object) -> None:
        self.closed = True

    def upload_dataset(self, filename: str, content: bytes) -> DatasetMetadata:
        self.uploads.append((filename, content))
        return self._metadata

    def delete_dataset(self, dataset_id: str) -> None:
        self.deletes.append(dataset_id)


def test_upload_submits_after_file_selection_and_records_the_dataset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _RecordingClient(_metadata())
    monkeypatch.setattr(upload, "ApiClient", lambda: client)
    content = b"region,amount\nnorth,10.5\nsouth,5.0\n"

    app = _render()
    submit = next(button for button in app.button if button.label == "Upload dataset")
    # The button must not depend on a disabled state computed before selection:
    # widgets inside a form do not rerun, so such a button could never enable.
    assert submit.disabled is False

    app.file_uploader[0].upload("sales.csv", content, "text/csv")
    app.run()

    submit = next(button for button in app.button if button.label == "Upload dataset")
    assert submit.disabled is False

    submit.click().run()

    assert client.uploads == [("sales.csv", content)]
    assert client.closed is True
    assert app.session_state[state_module.DATASET_ID] == DATASET_ID
    assert app.session_state[state_module.DATASET_METADATA].filename == "sales.csv"
    assert any("sales.csv is ready" in success.value for success in app.success)
    # A fresh uploader is rendered, so the same file cannot be submitted twice.
    assert app.session_state[state_module.UPLOAD_NONCE] == 1
    assert app.file_uploader[0].value is None


def test_delete_click_removes_the_dataset_without_widget_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _RecordingClient(_metadata())
    monkeypatch.setattr(upload, "ApiClient", lambda: client)
    history = [{"question": "how many rows?"}]
    last_answer = {"status": "answered"}

    app = AppTest.from_string(
        "from frontend.state import initialize_state\n"
        "initialize_state()\n"
        "from frontend.views import upload\n"
        "upload.render()\n"
    )
    app.session_state[state_module.DATASET_ID] = DATASET_ID
    app.session_state[state_module.DATASET_METADATA] = _metadata()
    app.session_state[state_module.ANALYSIS_HISTORY] = history
    app.session_state[state_module.LAST_ANSWER] = last_answer
    app.run()

    app.checkbox[0].check().run()
    delete = next(button for button in app.button if button.label == "Delete dataset")
    assert delete.disabled is False
    delete.click().run()

    assert client.deletes == [DATASET_ID]
    assert list(app.exception) == []
    assert app.session_state[state_module.DATASET_ID] is None
    assert app.session_state[state_module.DATASET_METADATA] is None
    assert app.session_state[state_module.ANALYSIS_HISTORY] == history
    assert app.session_state[state_module.LAST_ANSWER] == last_answer
    # The page re-renders in the empty state, and the confirmation widget is gone.
    assert any("No dataset is active" in info.value for info in app.info)
    assert len(app.checkbox) == 0


def test_upload_without_a_file_asks_for_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client = _RecordingClient(_metadata())
    monkeypatch.setattr(upload, "ApiClient", lambda: client)

    app = _render()
    button = next(item for item in app.button if item.label == "Upload dataset")
    button.click().run()

    assert list(app.exception) == []
    assert client.uploads == []
    assert any("Choose a CSV or Excel file" in item.value for item in app.warning)
