"""Frontend API client contracts for insights and optional narrative."""

from __future__ import annotations

import httpx
import pytest

from frontend.api_client import ApiClient, DatasetInsights, InsightNarrative
from frontend.errors import ErrorKind, FrontendError

BASE_URL = "http://backend.test:8000"
DATASET_ID = "a" * 32


def _client(handler) -> ApiClient:
    return ApiClient(BASE_URL, transport=httpx.MockTransport(handler))


def _insight_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": "ins-0123456789ab",
        "category": "data_quality",
        "kind": "duplicate_rows",
        "title": "Duplicate rows detected",
        "description": "2 rows repeat an earlier row.",
        "severity": "medium",
        "confidence": "high",
        "confidence_note": "Exact duplicate count.",
        "columns": [],
        "evidence": [
            {"metric": "duplicate_rows", "value": 2, "unit": None},
            {"metric": "duplicate_percentage", "value": 1.1, "unit": "%"},
        ],
        "sample_size": 182,
        "scope": "All 182 rows",
        "detection_method": "Exact full-row duplicate comparison.",
        "suggested_action": "Review duplicates in Prepare.",
    }
    payload.update(overrides)
    return payload


def _insights_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "row_count": 182,
        "column_count": 11,
        "insights": [_insight_payload()],
        "limits": {
            "max_insights": 20,
            "max_columns_scanned": 50,
            "max_correlation_columns": 15,
            "insights_truncated": False,
            "columns_truncated": False,
        },
        "limitations": ["Insights are descriptive findings."],
    }
    payload.update(overrides)
    return payload


def _narrative_payload(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "dataset_id": DATASET_ID,
        "narrative": {
            "headline": "Key findings",
            "overview": "A duplicate-row issue was found.",
            "insights": [
                {
                    "insight_id": "ins-0123456789ab",
                    "explanation": "Duplicate rows may distort totals.",
                    "suggested_action": "Review duplicates in Prepare.",
                }
            ],
            "follow_up_questions": ["Are duplicates expected?"],
            "source": "ai_assisted",
            "verified": True,
        },
    }
    payload.update(overrides)
    return payload


def test_get_insights_parses_the_bounded_response() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json=_insights_payload())

    with _client(handler) as client:
        result = client.get_insights(DATASET_ID)

    assert captured == {"method": "GET", "path": f"/datasets/{DATASET_ID}/insights"}
    assert isinstance(result, DatasetInsights)
    assert result.dataset_id == DATASET_ID
    assert result.insights[0].severity == "medium"
    assert result.insights[0].evidence[0].metric == "duplicate_rows"
    assert result.limits.max_insights == 20


@pytest.mark.parametrize(
    "payload",
    [
        _insights_payload(insights="not a list"),
        _insights_payload(insights=[_insight_payload(category="unknown")]),
        _insights_payload(insights=[_insight_payload(severity="critical")]),
        _insights_payload(insights=[_insight_payload(confidence="maybe")]),
        _insights_payload(insights=[_insight_payload(evidence="bad")]),
        _insights_payload(limits="bad"),
        _insights_payload(limitations=[1]),
        {"dataset_id": "b" * 32, "row_count": 1, "column_count": 1, "insights": [], "limits": {}, "limitations": []},
    ],
)
def test_get_insights_rejects_malformed_responses(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_insights(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_get_insights_rejects_a_dataset_mismatch() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_insights_payload(dataset_id="b" * 32))

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_insights(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_generate_insight_narrative_parses_verified_narrative() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(200, json=_narrative_payload())

    with _client(handler) as client:
        narrative = client.generate_insight_narrative(DATASET_ID)

    assert captured == {
        "method": "POST",
        "path": f"/datasets/{DATASET_ID}/insights/narrative",
    }
    assert isinstance(narrative, InsightNarrative)
    assert narrative.source == "ai_assisted"
    assert narrative.verified is True
    assert narrative.insights[0].insight_id == "ins-0123456789ab"


@pytest.mark.parametrize(
    "payload",
    [
        {"dataset_id": DATASET_ID, "narrative": "bad"},
        {"dataset_id": DATASET_ID, "narrative": {**_narrative_payload()["narrative"], "verified": False}},
        {"dataset_id": DATASET_ID, "narrative": {**_narrative_payload()["narrative"], "source": "unknown"}},
        {"dataset_id": DATASET_ID, "narrative": {**_narrative_payload()["narrative"], "insights": "bad"}},
        {"dataset_id": DATASET_ID, "narrative": {**_narrative_payload()["narrative"], "follow_up_questions": [1]}},
        {"dataset_id": "b" * 32, "narrative": _narrative_payload()["narrative"]},
    ],
)
def test_generate_insight_narrative_rejects_malformed_responses(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.generate_insight_narrative(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_generate_insight_narrative_maps_ai_disabled() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"error": "ai_disabled", "message": "AI is disabled."},
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.generate_insight_narrative(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 503
    assert excinfo.value.code == "ai_disabled"
