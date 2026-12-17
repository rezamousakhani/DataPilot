"""Frontend API client contracts for PDF report generation."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from frontend.api_client import ApiClient, ReportDownload
from frontend.errors import ErrorKind, FrontendError

BASE_URL = "http://backend.test:8000"
DATASET_ID = "a" * 32
PDF = b"%PDF-1.4\nreport bytes\n"


def _client(handler: Any) -> ApiClient:
    return ApiClient(BASE_URL, transport=httpx.MockTransport(handler))


def _pdf_response() -> httpx.Response:
    return httpx.Response(
        200,
        content=PDF,
        headers={
            "content-type": "application/pdf",
            "content-disposition": 'attachment; filename="sales-report.pdf"',
            "content-length": str(len(PDF)),
            "x-report-pages": "4",
            "x-report-sections": "cover,executive_summary,dataset,insights",
        },
    )


def test_generate_report_pdf_success_and_payload() -> None:
    captured: dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return _pdf_response()

    payload = {
        "title": "Quarterly report",
        "include_data_quality": True,
        "include_insights": True,
        "include_ai_narrative": False,
        "include_text_values": False,
    }
    with _client(handler) as client:
        result = client.generate_report_pdf(DATASET_ID, payload)

    assert captured["method"] == "POST"
    assert captured["path"] == f"/datasets/{DATASET_ID}/reports/pdf"
    assert captured["body"] == payload
    assert isinstance(result, ReportDownload)
    assert result.dataset_id == DATASET_ID
    assert result.filename == "sales-report.pdf"
    assert result.media_type == "application/pdf"
    assert result.data == PDF
    assert result.content_length == len(PDF)
    assert result.page_count == 4
    assert result.sections == ("cover", "executive_summary", "dataset", "insights")


def test_generate_report_pdf_maps_backend_errors() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={"error": "dataset_not_found", "message": "PRIVATE_BODY"},
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.generate_report_pdf(DATASET_ID, {"title": "x"})

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.code == "dataset_not_found"
    assert "PRIVATE_BODY" not in str(excinfo.value)


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(200, content=b"{}", headers={"content-type": "application/json"}),
        httpx.Response(200, content=b"", headers={"content-type": "application/pdf"}),
        httpx.Response(
            200,
            content=PDF,
            headers={"content-type": "application/pdf", "content-length": "999"},
        ),
    ],
    ids=["non_pdf", "empty", "length_mismatch"],
)
def test_generate_report_pdf_rejects_malformed_binary_responses(
    response: httpx.Response,
) -> None:
    with _client(lambda _request: response) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.generate_report_pdf(DATASET_ID, {"title": "x"})

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_generate_report_pdf_tolerates_missing_metadata() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=PDF,
            headers={"content-type": "application/pdf"},
        )

    with _client(handler) as client:
        result = client.generate_report_pdf(DATASET_ID, {"title": "x"})

    assert result.page_count is None
    assert result.sections == ()
    assert result.filename == "dataset.pdf"


@pytest.mark.parametrize("payload", [{}, "not a mapping", []])
def test_generate_report_pdf_validates_arguments(payload: object) -> None:
    with _client(lambda _request: _pdf_response()) as client:
        with pytest.raises(ValueError):
            client.generate_report_pdf(DATASET_ID, payload)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            client.generate_report_pdf("", {"title": "x"})
