"""Phase 9 Step 1: report schemas, deterministic composition, and privacy."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr, ValidationError

from datapilot.ai.insight_narrative import InsightNarrativeService
from datapilot.ai.provider import ProviderResult
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.pipeline import AnalysisPipeline, PipelineStep
from datapilot.analysis.plan import AnalysisPlan
from datapilot.api.app import create_app
from datapilot.api.quality import MAX_CORRELATION_COLUMNS, build_dataset_quality
from datapilot.core.errors import InvalidAnalysisPlanError
from datapilot.core.settings import Settings
from datapilot.data.profiling import describe_columns, profile_dataset, select_numeric_columns
from datapilot.data.session_store import DatasetSessionStore
from datapilot.insights import build_dataset_insights
from datapilot.reports import DEFAULT_REPORT_LIMITS, ReportComposer, ReportLimits
from datapilot.schemas.reports import (
    REDACTED_TEXT,
    ReportAnalysisRequest,
    ReportRequest,
)

CSV = (
    b"region,note,amount,when\n"
    b"north,alpha,10,2024-01-05\n"
    b"south,beta,20,2024-01-20\n"
    b"north,gamma,30,2024-02-02\n"
    b"south,alpha,40,2024-02-11\n"
    b"east,beta,50,2024-03-01\n"
    b"north,alpha,60,2024-03-15\n"
)
GENERATED_AT = datetime(2026, 12, 17, 12, 0, tzinfo=timezone.utc)
DATASET_ID = "a" * 32


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "dataset_storage_dir": tmp_path / "sessions",
    }
    values.update(overrides)
    return Settings(**values)


def _dataset(store: DatasetSessionStore, content: bytes = CSV) -> str:
    return store.create_dataset("sales.csv", BytesIO(content)).dataset_id


def _composer(settings: Settings, **kwargs: Any) -> ReportComposer:
    return ReportComposer(settings, AnalysisEngine(settings), **kwargs)


class FakeProvider:
    def __init__(self, contents: list[str]) -> None:
        self.contents = list(contents)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self, *, system: str, user: str, max_output_tokens: int
    ) -> ProviderResult:
        self.calls.append({"system": system, "user": user})
        content = self.contents.pop(0) if self.contents else "not json"
        return ProviderResult(content=content, model="m")


def _narrative_payload(insight_id: str) -> str:
    return json.dumps(
        {
            "headline": "Verified findings",
            "overview": "The deterministic engine found useful patterns.",
            "insights": [
                {
                    "insight_id": insight_id,
                    "explanation": "This finding should be reviewed.",
                    "suggested_action": "Inspect the evidence.",
                }
            ],
            "follow_up_questions": ["What drives this finding?"],
        }
    )


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------


def test_report_request_is_strict_and_bounded() -> None:
    assert ReportRequest().include_text_values is False

    with pytest.raises(ValidationError):
        ReportRequest(unexpected="x")  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        ReportRequest(include_ai_narrative=True, include_insights=False)
    with pytest.raises(ValidationError):
        ReportRequest(
            analyses=[ReportAnalysisRequest(plan={"operation": "count_rows"})] * 6
        )
    with pytest.raises(ValidationError):
        ReportAnalysisRequest(plan={"operation": "count_rows"}, extra=1)  # type: ignore[call-arg]


def test_report_request_accepts_single_plan_and_pipeline() -> None:
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(plan={"operation": "count_rows"}),
            ReportAnalysisRequest(
                plan={
                    "version": 1,
                    "steps": [
                        {
                            "id": "grouped",
                            "input": "dataset",
                            "plan": {
                                "operation": "group_by",
                                "group_by": ["region"],
                                "aggregations": [
                                    {"function": "sum", "column": "amount"}
                                ],
                            },
                        }
                    ],
                }
            ),
        ]
    )
    assert len(request.analyses) == 2


# ---------------------------------------------------------------------------
# Composition and mapping
# ---------------------------------------------------------------------------


def test_composer_maps_verified_quality_insights_and_sections(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    frame = store.load_dataset(dataset_id)
    profile = profile_dataset(frame, max_correlation_columns=MAX_CORRELATION_COLUMNS)
    quality = build_dataset_quality(
        dataset_id,
        profile,
        numeric_columns_total=len(select_numeric_columns(frame).columns),
    )
    insights = build_dataset_insights(frame, dataset_id=dataset_id)

    model = _composer(settings).compose(
        store,
        dataset_id,
        ReportRequest(),
        generated_at=GENERATED_AT,
    )

    assert model.dataset.dataset_id == dataset_id
    assert model.dataset.row_count == 6
    assert model.dataset.column_count == 4
    assert model.data_quality is not None
    assert model.data_quality.missing.missing_cells == quality.missing.missing_cells
    assert model.data_quality.duplicates.duplicate_rows == quality.duplicates.duplicate_rows
    assert model.descriptive_metrics is not None
    assert [item.name for item in model.descriptive_metrics.numeric_columns] == [
        item.name
        for item in quality.columns
        if item.numeric_statistics is not None
    ]
    assert [item.id for item in model.insights.insights] == [
        item.id for item in insights.insights
    ]
    assert {state.section: state.status for state in model.sections} == {
        "dataset": "included",
        "executive_summary": "included",
        "data_quality": "included",
        "descriptive_metrics": "included",
        "analyses": "omitted",
        "insights": "included",
        "narrative": "omitted",
        "methodology": "included",
    }
    assert model.metadata.generated_at == GENERATED_AT
    assert model.limits.max_model_bytes == DEFAULT_REPORT_LIMITS.max_model_bytes


def test_composer_executes_explicit_plan_and_pipeline(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    pipeline = AnalysisPipeline(
        steps=[
            PipelineStep(
                id="grouped",
                input="dataset",
                plan=AnalysisPlan(
                    operation="group_by",
                    group_by=["region"],
                    aggregations=[{"function": "sum", "column": "amount"}],
                ),
            )
        ]
    )
    request = ReportRequest(
        include_insights=False,
        analyses=[
            ReportAnalysisRequest(
                label="  Count  ",
                plan={"operation": "count_rows"},
            ),
            ReportAnalysisRequest(plan=pipeline),
        ],
    )

    model = _composer(settings).compose(store, dataset_id, request)

    assert len(model.analyses) == 2
    assert model.analyses[0].label == "Count"
    assert model.analyses[0].rows == [{"row_count": 6}]
    assert model.analyses[0].plan.operation == "count_rows"
    assert model.analyses[1].operation == "group_by"
    assert len(model.analyses[1].pipeline_steps) == 1
    assert model.analyses[1].pipeline_steps[0].step_id == "grouped"
    assert model.analyses[1].limitations
    assert "count_rows" not in json.dumps(
        model.analyses[0].model_dump()
    ).lower() or model.analyses[0].plan.operation == "count_rows"


def test_composer_rejects_an_invalid_analysis_plan(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={"operation": "sum", "column": "missing_column"}
            )
        ]
    )

    with pytest.raises(InvalidAnalysisPlanError):
        _composer(settings).compose(store, dataset_id, request)


# ---------------------------------------------------------------------------
# Privacy projection
# ---------------------------------------------------------------------------


def test_privacy_projection_excludes_raw_cells_values_sql_and_paths(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    content = (
        b"region,note,amount\n"
        b"north,RAW_CELL_SENTINEL_91,10\n"
        b"south,RAW_CELL_SENTINEL_91,20\n"
        b"north,other,30\n"
        b"south,other,40\n"
    )
    dataset_id = _dataset(store, content)
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "sum",
                    "column": "amount",
                    "filters": [
                        {
                            "column": "region",
                            "operator": "eq",
                            "value": "FILTER_SENTINEL_91",
                        }
                    ],
                }
            )
        ]
    )

    model = _composer(settings).compose(store, dataset_id, request)
    text = model.model_dump_json()

    assert "RAW_CELL_SENTINEL_91" not in text
    assert "FILTER_SENTINEL_91" not in text
    assert "SELECT" not in text
    assert "parameter_count" not in text
    assert '"sql"' not in text.lower()
    assert "most_frequent_values" not in text
    assert str(settings.dataset_storage_dir) not in text


def test_text_values_can_be_included_explicitly_and_are_bounded(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    request = ReportRequest(
        include_text_values=True,
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "amount"}],
                }
            )
        ],
    )
    model = _composer(settings).compose(store, dataset_id, request)

    assert model.analyses[0].rows
    assert any("north" in str(row.get("region")) for row in model.analyses[0].rows)
    assert any(
        "text values from verified results are included" in item.lower()
        for item in model.methodology.privacy_notes
    )


# ---------------------------------------------------------------------------
# Bounds / limitations / lifecycle
# ---------------------------------------------------------------------------


def test_report_model_size_limit_trims_optional_sections(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    limits = ReportLimits(max_model_bytes=3000)
    request = ReportRequest(
        analyses=[ReportAnalysisRequest(plan={"operation": "count_rows"})]
    )
    model = _composer(settings, limits=limits).compose(store, dataset_id, request)

    assert len(model.model_dump_json().encode("utf-8")) <= 3000
    assert model.truncation.model_truncated is True
    assert any(
        state.section == "analyses" and state.status == "omitted"
        for state in model.sections
    )


def test_dataset_isolation_and_derived_versions_have_their_own_reports(
    tmp_path: Path,
) -> None:
    settings = _settings(tmp_path)
    app = create_app(settings)
    with TestClient(app) as client:
        first = client.post(
            "/datasets", files={"file": ("s.csv", CSV, "text/csv")}
        ).json()["dataset_id"]
        second = client.post(
            "/datasets",
            files={"file": ("s.csv", b"x\n1\n2\n3\n4\n5\n6\n", "text/csv")},
        ).json()["dataset_id"]
        applied = client.post(
            f"/datasets/{first}/preparations/apply",
            json={
                "operation_id": "op-report-01",
                "plan": {"operations": [{"kind": "drop_columns", "columns": ["note"]}]},
            },
        )
        derived = applied.json()["dataset_id"]
        store = app.state.dataset_store
        composer = _composer(settings)
        first_model = composer.compose(store, first)
        second_model = composer.compose(store, second)
        derived_model = composer.compose(store, derived)

    assert first_model.dataset.dataset_id == first
    assert second_model.dataset.dataset_id == second
    assert derived_model.dataset.dataset_id == derived
    assert derived_model.dataset.lineage.is_derived is True
    assert derived_model.dataset.lineage.parent_dataset_id == first
    assert "note" in [column.name for column in first_model.dataset.columns]
    assert "note" not in [column.name for column in derived_model.dataset.columns]


def test_composition_does_not_mutate_the_dataset(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    metadata_before = store.get_metadata(dataset_id).model_dump(mode="json")
    frame_before = store.load_dataset(dataset_id).copy(deep=True)
    preview_before = store.load_dataset(dataset_id).head(20).to_dict(orient="records")

    _composer(settings).compose(
        store,
        dataset_id,
        ReportRequest(analyses=[ReportAnalysisRequest(plan={"operation": "count_rows"})]),
    )

    assert store.get_metadata(dataset_id).model_dump(mode="json") == metadata_before
    pd.testing.assert_frame_equal(store.load_dataset(dataset_id), frame_before)
    assert store.load_dataset(dataset_id).head(20).to_dict(orient="records") == preview_before


@pytest.mark.parametrize(
    "content",
    [
        b"a,b\n1,2\n",
        b"a,b\n5,5\n5,5\n5,5\n5,5\n5,5\n",
        b"a,b\n1,NaN\n2,inf\n3,-inf\n4,5\n5,6\n",
    ],
    ids=["small", "constant", "missing_nonfinite"],
)
def test_edge_datasets_compose_without_misleading_findings(
    tmp_path: Path, content: bytes
) -> None:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store, content)
    model = _composer(settings).compose(store, dataset_id)

    assert model.dataset.dataset_id == dataset_id
    assert model.executive_summary.text
    assert model.methodology.limitations
    assert len(model.insights.insights) <= DEFAULT_REPORT_LIMITS.max_insights


# ---------------------------------------------------------------------------
# AI narrative
# ---------------------------------------------------------------------------


def test_ai_narrative_is_validated_and_provider_payload_is_redacted(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        ai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        ai_model="m",
    )
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    insights = build_dataset_insights(store.load_dataset(dataset_id), dataset_id=dataset_id)
    provider = FakeProvider([_narrative_payload(insights.insights[0].id)])
    service = InsightNarrativeService(settings, provider)

    model = _composer(settings, narrative_service=service).compose(
        store,
        dataset_id,
        ReportRequest(include_ai_narrative=True),
    )

    assert model.narrative.status == "included"
    assert model.narrative.source == "ai_assisted"
    assert model.narrative.headline == "Verified findings"
    assert provider.calls
    assert "most_frequent_values" not in provider.calls[0]["user"]
    assert "sql" not in provider.calls[0]["user"].lower()


def test_ai_disabled_and_provider_failure_keep_deterministic_report(
    tmp_path: Path,
) -> None:
    settings = _settings(
        tmp_path,
        ai_enabled=True,
        openai_api_key=SecretStr("sk-test"),
        ai_model="m",
    )
    store = DatasetSessionStore(settings)
    dataset_id = _dataset(store)
    disabled = _composer(settings).compose(
        store, dataset_id, ReportRequest(include_ai_narrative=True)
    )
    assert disabled.narrative.status == "unavailable"
    assert disabled.narrative.reason == "ai_disabled"
    assert disabled.executive_summary.text

    provider = FakeProvider(["not json"])
    service = InsightNarrativeService(settings, provider)
    fallback = _composer(settings, narrative_service=service).compose(
        store, dataset_id, ReportRequest(include_ai_narrative=True)
    )
    assert fallback.narrative.status == "included"
    assert fallback.narrative.source == "deterministic_fallback"
    assert fallback.executive_summary.text
