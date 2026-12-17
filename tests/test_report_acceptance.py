"""Practical end-to-end acceptance for the complete PDF reporting workflow."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfReader

from datapilot.analysis.engine import AnalysisEngine
from datapilot.api.app import create_app
from datapilot.core.settings import Settings
from datapilot.reports import ReportComposer, ReportLimits, ReportRenderer
from datapilot.schemas.reports import ReportAnalysisRequest, ReportRequest

SAMPLE_CSV = Path("samples/retail_sales.csv").read_bytes()


def _text(pdf_bytes: bytes) -> str:
    return "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(pdf_bytes)).pages)


def _formatted(value: Any) -> str:
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, int):
        return f"{value:,}"
    if isinstance(value, float):
        return f"{value:,.4f}".rstrip("0").rstrip(".") or "0"
    return str(value)


def test_end_to_end_report_workflow_is_readable_and_verified(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    app = create_app(settings)
    request = ReportRequest(
        title="Retail Sales Report",
        include_ai_narrative=True,
        analyses=[
            ReportAnalysisRequest(
                label="Sales by region",
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "sales_amount"}],
                },
            )
        ],
    )
    with TestClient(app) as client:
        dataset_id = client.post(
            "/datasets",
            files={"file": ("retail_sales.csv", SAMPLE_CSV, "text/csv")},
        ).json()["dataset_id"]
        store = app.state.dataset_store
        model = ReportComposer(settings, AnalysisEngine(settings)).compose(
            store,
            dataset_id,
            request,
        )
        rendered = ReportRenderer().render(model)
        response = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json=request.model_dump(),
        )

    assert response.status_code == 200
    assert response.content.startswith(b"%PDF-")
    assert response.headers["content-type"] == "application/pdf"
    assert int(response.headers["content-length"]) == len(response.content)
    assert int(response.headers["x-report-pages"]) == rendered.page_count
    assert response.headers["cache-control"] == "no-store"
    assert "retail_sales-report.pdf" in response.headers["content-disposition"]

    reader = PdfReader(io.BytesIO(response.content))
    assert len(reader.pages) == rendered.page_count
    text = _text(response.content)
    for section in (
        "Retail Sales Report",
        "Executive Summary",
        "Dataset Overview",
        "Data Quality",
        "Descriptive Statistics",
        "Analysis Results",
        "Automatic Insights",
        "AI Narrative",
        "Methodology",
    ):
        assert section in text
    assert "AI narrative is disabled on this backend." in text
    assert "Page 2 of" in text

    # Values in the PDF agree with the verified backend report model.
    assert _formatted(model.data_quality.missing.missing_cells) in text
    assert _formatted(model.data_quality.duplicates.duplicate_rows) in text
    for row in model.analyses[0].rows:
        for value in row.values():
            assert _formatted(value) in text

    for forbidden in (
        "SELECT",
        "parameter_count",
        "ORD-10078",
        "OPENAI_API_KEY",
        "sk-",
        "/tmp/",
    ):
        assert forbidden not in text
        assert forbidden.encode() not in response.content


def test_truncation_notices_are_readable_in_pdf(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    app = create_app(settings)
    request = ReportRequest(
        analyses=[
            ReportAnalysisRequest(
                plan={
                    "operation": "group_by",
                    "group_by": ["region"],
                    "aggregations": [{"function": "sum", "column": "sales_amount"}],
                }
            )
        ]
    )
    with TestClient(app) as client:
        dataset_id = client.post(
            "/datasets",
            files={"file": ("retail_sales.csv", SAMPLE_CSV, "text/csv")},
        ).json()["dataset_id"]
        composer = ReportComposer(
            settings,
            AnalysisEngine(settings),
            limits=ReportLimits(
                max_insights=2,
                max_columns=3,
                max_analysis_rows=2,
                max_quality_warnings=1,
                max_correlation_pairs=1,
            ),
        )
        model = composer.compose(app.state.dataset_store, dataset_id, request)
        rendered = ReportRenderer().render(model)

    text = _text(rendered.pdf_bytes)
    assert model.truncation.analysis_rows_truncated is True
    assert model.truncation.insights_truncated is True
    assert "truncated" in text.lower()
    assert "Truncation notices" in text
    assert len(rendered.pdf_bytes) == rendered.content_length


def test_long_tables_span_pages_with_repeated_headers(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    app = create_app(settings)
    columns = [f"column_{index:02d}" for index in range(80)]
    row = ",".join(["1"] * len(columns))
    content = (
        ",".join(columns) + "\n" + "\n".join(row for _ in range(8)) + "\n"
    ).encode()
    with TestClient(app) as client:
        dataset_id = client.post(
            "/datasets",
            files={"file": ("wide.csv", content, "text/csv")},
        ).json()["dataset_id"]
        response = client.post(
            f"/datasets/{dataset_id}/reports/pdf",
            json=ReportRequest().model_dump(),
        )

    assert response.status_code == 200
    reader = PdfReader(io.BytesIO(response.content))
    assert len(reader.pages) >= 5
    pages_text = [page.extract_text() or "" for page in reader.pages]
    assert sum("Analysis kind" in page for page in pages_text) >= 2
    assert any("column_00" in page for page in pages_text)


@pytest.mark.parametrize(
    "payload,expected_error",
    [
        ({"unexpected": "PRIVATE_SENTINEL"}, 422),
        ({"analyses": [{"plan": {"operation": "sum", "column": "missing"}}]}, 400),
    ],
)
def test_api_errors_never_expose_internal_details(
    tmp_path: Path, payload: dict[str, Any], expected_error: int
) -> None:
    settings = Settings(_env_file=None, dataset_storage_dir=tmp_path / "sessions")
    app = create_app(settings)
    with TestClient(app) as client:
        dataset_id = client.post(
            "/datasets",
            files={"file": ("retail_sales.csv", SAMPLE_CSV, "text/csv")},
        ).json()["dataset_id"]
        response = client.post(
            f"/datasets/{dataset_id}/reports/pdf", json=payload
        )

    assert response.status_code == expected_error
    for forbidden in ("PRIVATE_SENTINEL", "SELECT", "Traceback", "/tmp/"):
        assert forbidden not in response.text
