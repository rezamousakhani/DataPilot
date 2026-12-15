"""End-to-end verification of the essential DataPilot journey.

Part 1 drives the real API through the real frontend client: sample upload,
preview, quality, preparation preview/apply, version opening, deterministic
analysis, snapshot export, and the disabled-AI refusal.

Part 2 proves the AI path still records history end to end: the real FastAPI
app, the real ``/ask`` pipeline, and the real Analyst/History views. The model
provider is the only stand-in — it returns a fixed valid plan, so no network or
credential is involved. Everything else is production code.
"""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import datapilot.api.app as app_module
from datapilot.ai.provider import ProviderResult
from datapilot.core.settings import Settings
from frontend import history as history_module
from frontend import samples as samples_module
from frontend import state as state_module
from frontend.api_client import ApiClient
from frontend.errors import ErrorKind, FrontendError
from frontend.views import analyst

PLAN = {
    "version": 1,
    "operations": [{"kind": "drop_duplicates", "columns": None}],
}

_AI_PLAN = {
    "status": "planned",
    "plan": {
        "operation": "count_rows",
        "column": None,
        "aggregations": [],
        "group_by": [],
        "date_grouping": None,
        "filters": [],
        "sort": [],
        "limit": 100,
    },
}


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    return Settings(
        _env_file=None,
        dataset_storage_dir=tmp_path / "sessions",
        **overrides,
    )


def _client_for(app) -> tuple[TestClient, ApiClient]:
    transport_client = TestClient(app)

    def handler(request: httpx.Request) -> httpx.Response:
        upstream = transport_client.request(
            request.method,
            request.url.path,
            params=dict(request.url.params),
            content=request.content,
            headers={"content-type": request.headers.get("content-type", "")},
        )
        return httpx.Response(
            upstream.status_code,
            content=upstream.content,
            headers=dict(upstream.headers),
        )

    client = ApiClient(
        "http://backend.test", transport=httpx.MockTransport(handler)
    )
    return transport_client, client


# ---------------------------------------------------------------------------
# Part 1: sample -> prepare -> version -> deterministic analysis -> export
# ---------------------------------------------------------------------------


def _expected_region_totals(sample: samples_module.SampleDataset) -> dict[str, float]:
    """Compute the expected totals independently with the stdlib CSV reader."""

    reader = csv.DictReader(io.StringIO(sample.content().decode("utf-8")))
    fieldnames = list(reader.fieldnames or [])
    seen: set[tuple[str, ...]] = set()
    totals: dict[str, float] = {}
    for row in reader:
        key = tuple(row[name] for name in fieldnames)
        if key in seen:
            continue
        seen.add(key)
        totals[row["region"]] = totals.get(row["region"], 0.0) + float(
            row["sales_amount"]
        )
    return totals


def test_demo_journey_from_sample_to_verified_analysis(tmp_path: Path) -> None:
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None
    question = sample.questions[0]
    transport_client, client = _client_for(app_module.create_app(_settings(tmp_path)))

    with transport_client:
        with client:
            # 1. Load the sample through the normal upload path.
            uploaded = client.upload_dataset(sample.filename, sample.content())
            source_id = uploaded.dataset_id
            assert uploaded.row_count == 182
            assert uploaded.column_count == 11

            # 2. Inspect metadata, schema, and a bounded preview.
            metadata = client.get_dataset_metadata(source_id)
            assert metadata.dataset_id == source_id
            assert metadata.row_count == 182
            preview = client.get_preview(source_id, limit=5)
            assert preview.returned_rows == 5
            assert "region" in preview.columns
            assert "sales_amount" in preview.columns
            schema = client.get_schema(source_id)
            kinds = schema.kinds
            assert kinds["region"] == "string"
            assert kinds["sales_amount"] == "numeric"
            assert kinds["order_date"] == "datetime"
            assert kinds["returned"] == "boolean"

            # 3. Inspect data quality.
            quality = client.get_quality(source_id)
            assert quality.row_count == 182
            assert quality.column_count == 11
            assert quality.duplicates.duplicate_rows == 2
            assert quality.missing.missing_cells > 0
            assert quality.correlation.available is True
            assert "sales_amount" in quality.correlation.matrix

            # 4. Preview a preparation operation without storing anything.
            previewed = client.preview_preparation(source_id, PLAN, limit=5)
            assert previewed.dataset_id == source_id
            assert previewed.source.row_count == 182
            assert previewed.result.row_count == 180
            assert previewed.effects[0].rows_before == 182
            assert previewed.effects[0].rows_after == 180
            assert client.get_dataset_metadata(source_id).row_count == 182

            # 5. Apply the plan; a replay returns the same version.
            applied = client.apply_preparation(source_id, "e2e-retail-01", PLAN)
            assert applied.created is True
            assert applied.parent_dataset_id == source_id
            derived_id = applied.dataset_id
            assert derived_id != source_id
            assert applied.result.row_count == 180
            replayed = client.apply_preparation(source_id, "e2e-retail-01", PLAN)
            assert replayed.created is False
            assert replayed.dataset_id == derived_id

            # 6. Open the derived version and confirm the original is untouched.
            versions = client.get_versions(derived_id)
            assert versions.complete is True
            assert [v.dataset_id for v in versions.versions] == [
                source_id,
                derived_id,
            ]
            assert versions.source is not None
            assert versions.source.dataset_id == source_id
            derived_metadata = client.get_dataset_metadata(derived_id)
            assert derived_metadata.row_count == 180
            assert derived_metadata.filename == "retail_sales-prepared.csv"
            assert client.get_dataset_metadata(source_id).row_count == 182
            derived_quality = client.get_quality(derived_id)
            assert derived_quality.duplicates.duplicate_rows == 0

            # 7-8. Execute a deterministic analysis and verify the result
            # against an independent calculation over the sample file.
            result = client.run_analysis(derived_id, question.plan_payload())
            assert result.dataset_id == derived_id
            assert result.analysis.operation == "group_by"
            assert result.analysis.matched_row_count == 180
            assert result.analysis.result_row_count == 4
            assert result.analysis.truncated is False
            assert result.execution.engine == "duckdb"

            expected = _expected_region_totals(sample)
            actual = {
                row["region"]: row["sum_sales_amount"]
                for row in result.analysis.rows
            }
            assert set(actual) == set(expected)
            for region, total in expected.items():
                assert actual[region] == pytest.approx(total, rel=1e-9)
            totals_in_order = [
                row["sum_sales_amount"] for row in result.analysis.rows
            ]
            assert totals_in_order == sorted(totals_in_order, reverse=True)

            # 9. The snapshot export returns the same 180-row derived dataset.
            download = client.download_dataset(derived_id, "csv")
            assert download.filename == "retail_sales-prepared.csv"
            exported_rows = list(
                csv.DictReader(io.StringIO(download.data.decode("utf-8")))
            )
            assert len(exported_rows) == 180
            assert "sales_amount" in exported_rows[0]

            # With AI disabled the /ask path is a clean, safe refusal and the
            # deterministic endpoint above still worked.
            with pytest.raises(FrontendError) as excinfo:
                client.ask_dataset(source_id, "How many orders are in the dataset?")
            assert excinfo.value.kind is ErrorKind.HTTP
            assert excinfo.value.status_code == 503
            assert excinfo.value.code == "ai_disabled"


# ---------------------------------------------------------------------------
# Part 2: real /ask pipeline (fake model) -> Analyst view -> history
# ---------------------------------------------------------------------------


class _FixedPlanProvider:
    """Stands in for the model only; the deterministic pipeline is real."""

    def __init__(self, **_kwargs: object) -> None:
        self.calls = 0

    def complete(self, *, system: str, user: str, max_output_tokens: int):
        self.calls += 1
        return ProviderResult(content=json.dumps(_AI_PLAN), model="test-model")

    def close(self) -> None:
        pass


def test_answered_analysis_is_recorded_and_revisited_in_history(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(app_module, "OpenAICompatibleProvider", _FixedPlanProvider)
    settings = _settings(
        tmp_path,
        ai_enabled=True,
        openai_api_key="test-key",
        ai_model="test-model",
    )
    app = app_module.create_app(settings)
    sample = samples_module.get_sample("retail_sales")
    assert sample is not None

    transport_client = TestClient(app)
    with transport_client:

        def handler(request: httpx.Request) -> httpx.Response:
            upstream = transport_client.request(
                request.method,
                request.url.path,
                params=dict(request.url.params),
                content=request.content,
                headers={
                    "content-type": request.headers.get("content-type", "")
                },
            )
            return httpx.Response(
                upstream.status_code,
                content=upstream.content,
                headers=dict(upstream.headers),
            )

        def make_client() -> ApiClient:
            return ApiClient(
                "http://backend.test", transport=httpx.MockTransport(handler)
            )

        with make_client() as setup_client:
            uploaded = setup_client.upload_dataset(
                sample.filename, sample.content()
            )

        monkeypatch.setattr(analyst, "ApiClient", make_client)

        script = (
            "from frontend.state import initialize_state\n"
            "initialize_state()\n"
            "from frontend.views import analyst\n"
            "analyst.render()\n"
        )
        app_test = AppTest.from_string(script)
        state_module.set_active_dataset(
            uploaded.dataset_id, uploaded, app_test.session_state
        )
        state_module.set_active_sample(
            sample.sample_id, uploaded.dataset_id, app_test.session_state
        )
        app_test.run()

        question = "How many orders are in the dataset?"
        app_test.text_area[0].set_value(question)
        next(b for b in app_test.button if b.label == "Ask").click().run()

        assert list(app_test.exception) == []
        assert "Answer" in [s.value for s in app_test.subheader]
        assert any("182" in m.value for m in app_test.markdown)

        entries = history_module.valid_entries(
            app_test.session_state[state_module.ANALYSIS_HISTORY]
        )
        assert len(entries) == 1
        entry = entries[0]
        assert entry.dataset_id == uploaded.dataset_id
        assert entry.dataset_filename == sample.filename
        assert entry.question == question
        assert entry.answer.answered is True
        assert entry.answer.analysis is not None
        assert entry.answer.analysis.rows == ({"row_count": 182},)

        # Revisit the recorded analysis through the History view.
        history_test = AppTest.from_string(
            "from frontend.state import initialize_state\n"
            "initialize_state()\n"
            "from frontend.views import history\n"
            "history.render()\n"
        )
        history_test.session_state[state_module.ANALYSIS_HISTORY] = list(entries)
        history_test.run()

        assert list(history_test.exception) == []
        assert any(
            "Historical result" in info.value for info in history_test.info
        )
        assert "Recorded analysis" in [
            subheader.value for subheader in history_test.subheader
        ]
        assert len(history_test.dataframe) == 1
