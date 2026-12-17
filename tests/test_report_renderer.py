"""Phase 9 Step 2: professional PDF rendering from the validated report model."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import KeepTogether, LongTable, Paragraph, Table

from datapilot.ai.insight_narrative import InsightNarrativeService
from datapilot.ai.provider import ProviderResult
from datapilot.analysis.engine import AnalysisEngine
from datapilot.api.app import create_app
from datapilot.core.settings import Settings
from datapilot.data.session_store import DatasetSessionStore
from datapilot.reports import (
    MAX_REPORT_PDF_BYTES,
    ReportComposer,
    ReportLimits,
    ReportRenderError,
    ReportRenderer,
)
from datapilot.schemas.reports import ReportAnalysisRequest, ReportModel, ReportRequest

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


def _settings(tmp_path: Path, **overrides: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "dataset_storage_dir": tmp_path / "sessions",
    }
    values.update(overrides)
    return Settings(**values)


def _model(
    tmp_path: Path,
    request: ReportRequest | None = None,
    *,
    content: bytes = CSV,
    limits: ReportLimits | None = None,
    narrative_service: InsightNarrativeService | None = None,
) -> ReportModel:
    settings = _settings(tmp_path)
    store = DatasetSessionStore(settings)
    dataset_id = store.create_dataset("sales.csv", BytesIO(content)).dataset_id
    composer = ReportComposer(
        settings,
        AnalysisEngine(settings),
        narrative_service=narrative_service,
        **({"limits": limits} if limits is not None else {}),
    )
    return composer.compose(
        store,
        dataset_id,
        request or ReportRequest(),
        generated_at=GENERATED_AT,
    )


def _flowable_text(flowable: Any) -> list[str]:
    if isinstance(flowable, Paragraph):
        return [flowable.text]
    if isinstance(flowable, (Table, LongTable)):
        text: list[str] = []
        for row in getattr(flowable, "_cellvalues", []):
            for cell in row:
                text.extend(_flowable_text(cell))
        return text
    if isinstance(flowable, KeepTogether):
        text = []
        for child in getattr(flowable, "_content", []):
            text.extend(_flowable_text(child))
        return text
    return []


def _story_text(story: list[Any]) -> str:
    return "\n".join(
        text for flowable in story for text in _flowable_text(flowable)
    )


class _FakeProvider:
    def __init__(self, content: str) -> None:
        self.content = content

    def complete(self, **_kwargs: Any) -> ProviderResult:
        return ProviderResult(content=self.content, model="m")


# ---------------------------------------------------------------------------
# Core output
# ---------------------------------------------------------------------------


def test_renderer_produces_valid_pdf_with_metadata(tmp_path: Path) -> None:
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "amount"}],
                }
            )
        ]
    )
    model = _model(tmp_path, request)
    result = ReportRenderer().render(model)

    assert result.pdf_bytes.startswith(b"%PDF-")
    assert b"/Type /Catalog" in result.pdf_bytes
    assert result.content_type == "application/pdf"
    assert result.content_length == len(result.pdf_bytes)
    assert result.filename == "sales-report.pdf"
    assert result.page_count >= 2
    assert len(re.findall(rb"/Type\s*/Page\b", result.pdf_bytes)) == result.page_count
    assert result.sections_rendered[0] == "cover"
    assert "executive_summary" in result.sections_rendered
    assert "dataset" in result.sections_rendered
    assert "analyses" in result.sections_rendered
    assert "insights" in result.sections_rendered


def test_story_renders_available_sections_and_omits_disabled_ones(tmp_path: Path) -> None:
    request = ReportRequest(
        include_data_quality=False,
        include_descriptive_metrics=False,
        include_insights=False,
    )
    model = _model(tmp_path, request)
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "Executive Summary" in text
    assert "Dataset Overview" in text
    assert "Methodology &amp; Limitations" in text
    assert "Data Quality" not in text
    assert "Descriptive Statistics" not in text
    assert "Automatic Insights" not in text
    assert "AI Narrative" not in text
    result = ReportRenderer().render(model)
    assert "data_quality" not in result.sections_rendered
    assert "insights" not in result.sections_rendered
    assert result.pdf_bytes.startswith(b"%PDF-")


def test_unavailable_narrative_gets_a_clean_state(tmp_path: Path) -> None:
    settings = _settings(tmp_path, ai_enabled=False)
    store = DatasetSessionStore(settings)
    dataset_id = store.create_dataset("sales.csv", BytesIO(CSV)).dataset_id
    model = ReportComposer(settings, AnalysisEngine(settings)).compose(
        store,
        dataset_id,
        ReportRequest(include_ai_narrative=True),
    )
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "AI Narrative" in text
    assert "AI narrative is disabled" in text
    assert model.narrative.status == "unavailable"
    assert ReportRenderer().render(model).pdf_bytes.startswith(b"%PDF-")


def test_pagination_repeats_data_table_headers(tmp_path: Path) -> None:
    columns = [f"column_{index:02d}" for index in range(60)]
    row = ",".join(["1"] * len(columns))
    content = (
        (",".join(columns) + "\n").encode()
        + ("\n".join(row for _ in range(6)) + "\n").encode()
    )
    model = _model(tmp_path, ReportRequest(), content=content)
    story = ReportRenderer().build_story(model)
    tables = [item for item in story if isinstance(item, LongTable)]

    assert tables
    assert all(table.repeatRows == 1 for table in tables)
    result = ReportRenderer().render(model)
    assert result.page_count >= 3


def test_long_text_and_multilingual_labels_are_escaped_and_bounded(tmp_path: Path) -> None:
    long_name = "Région & Прибыль <2024> " + "x" * 60
    content = (
        f"{long_name},amount,日本語\n".encode("utf-8")
        + b"north,10,alpha\nsouth,20,beta\nnorth,30,gamma\nsouth,40,delta\nnorth,50,alpha\nsouth,60,beta\n"
    )
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "group_by",
                    "group_by": [long_name],
                    "aggregations": [{"function": "sum", "column": "amount"}],
                }
            )
        ]
    )
    model = _model(tmp_path, request, content=content)
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "&amp;" in text
    assert "&lt;2024&gt;" in text
    assert "<2024>" not in text
    assert "日本語" in text
    result = ReportRenderer().render(model)
    assert result.pdf_bytes.startswith(b"%PDF-")
    assert result.content_length > 0


def test_chart_uses_only_verified_report_rows(tmp_path: Path) -> None:
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "amount"}],
                }
            )
        ]
    )
    model = _model(tmp_path, request)
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "Chart: sum_amount by region" in text
    assert "verified returned rows only" in text
    assert ReportRenderer().render(model).pdf_bytes.startswith(b"%PDF-")


# ---------------------------------------------------------------------------
# Edge states, privacy, and bounds
# ---------------------------------------------------------------------------


def test_empty_small_and_partial_sections_render_cleanly(tmp_path: Path) -> None:
    request = ReportRequest(
        include_data_quality=False,
        include_descriptive_metrics=False,
        analyses=[],
    )
    model = _model(tmp_path, request, content=b"a,b\n1,2\n")
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "No strong insights were detected" in text
    assert "No result rows" not in text
    result = ReportRenderer().render(model)
    assert result.page_count >= 2
    assert "analyses" not in result.sections_rendered


def test_missing_and_non_finite_values_do_not_break_layout(tmp_path: Path) -> None:
    content = b"a,b\n1,NaN\n2,inf\n3,-inf\n4,5\n5,6\n"
    model = _model(tmp_path, ReportRequest(), content=content)
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "—" in text
    result = ReportRenderer().render(model)
    assert result.pdf_bytes.startswith(b"%PDF-")


def test_truncation_notices_are_visible(tmp_path: Path) -> None:
    limits = ReportLimits(
        max_analysis_rows=2,
        max_insights=1,
        max_columns=3,
        max_correlation_pairs=1,
        max_quality_warnings=1,
    )
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "amount"}],
                }
            )
        ]
    )
    model = _model(tmp_path, request, limits=limits)
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "truncated" in text.lower()
    assert model.truncation.analysis_rows_truncated is True
    assert ReportRenderer().render(model).pdf_bytes.startswith(b"%PDF-")


def test_no_sensitive_content_or_raw_markup_in_renderer_story(tmp_path: Path) -> None:
    content = (
        b"region,note,amount\n"
        b"north,RAW_CELL_SENTINEL_91,10\n"
        b"south,RAW_CELL_SENTINEL_91,20\n"
        b"north,other,30\n"
        b"south,other,40\n"
    )
    request = ReportRequest(
        title="<script>unsafe title</script>",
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
        ],
    )
    model = _model(tmp_path, request, content=content)
    story = ReportRenderer().build_story(model)
    text = _story_text(story)

    assert "RAW_CELL_SENTINEL_91" not in text
    assert "FILTER_SENTINEL_91" not in text
    assert "SELECT" not in text
    assert "parameter_count" not in text
    assert "&lt;script&gt;" in text
    assert "<script>" not in text
    assert ReportRenderer().render(model).pdf_bytes.startswith(b"%PDF-")


def test_output_size_limit_is_enforced(tmp_path: Path) -> None:
    model = _model(tmp_path)
    with pytest.raises(ReportRenderError, match="size limit"):
        ReportRenderer(max_pdf_bytes=1024).render(model)


def test_malformed_report_input_is_rejected() -> None:
    renderer = ReportRenderer()
    with pytest.raises(ReportRenderError):
        renderer.render({"metadata": {}})  # type: ignore[arg-type]
    with pytest.raises(ReportRenderError):
        renderer.build_story(None)  # type: ignore[arg-type]


def test_render_structure_is_deterministic(tmp_path: Path) -> None:
    model = _model(tmp_path)
    first = ReportRenderer().render(model)
    second = ReportRenderer().render(model)

    assert first.filename == second.filename
    assert first.page_count == second.page_count
    assert first.content_length == second.content_length
    assert first.sections_rendered == second.sections_rendered
    assert first.pdf_bytes[:5] == second.pdf_bytes[:5]


def test_bundled_fonts_and_license_are_present(tmp_path: Path) -> None:
    assets = Path(__file__).resolve().parents[1] / "src" / "datapilot" / "reports" / "assets"
    assert (assets / "NotoSans-Regular.ttf").is_file()
    assert (assets / "NotoSans-Bold.ttf").is_file()
    license_text = (assets / "NotoSans-OFL.txt").read_text(encoding="utf-8")
    assert "SIL Open Font License" in license_text
    assert MAX_REPORT_PDF_BYTES == 8 * 1024 * 1024
