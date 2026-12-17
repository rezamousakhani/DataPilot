"""The ``/ask`` endpoint on the frontend client.

Contracts are asserted against ``src/datapilot/schemas/ask.py`` and
``src/datapilot/api/routes/ai.py``: ``POST /datasets/{id}/ask`` takes
``{"question": str}`` with ``extra="forbid"`` and returns a discriminated union
on ``status`` — ``answered`` with ``plan``/``analysis``/``explanation``, or
``unsupported`` with ``reason_code``.
"""

from __future__ import annotations

import copy
import json

import httpx
import pytest

from frontend.api_client import (
    ASK_QUESTION_MAX_CHARS,
    ApiClient,
    AskAggregation,
    AskAnswer,
    AskDateGrouping,
    AskFilter,
    AskSort,
)
from frontend.errors import ErrorKind, FrontendError

BASE_URL = "http://backend.test:8000"
DATASET_ID = "a" * 32


def _client(handler) -> ApiClient:
    return ApiClient(BASE_URL, transport=httpx.MockTransport(handler))


def _analysis(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "operation": "count_rows",
        "columns_used": [],
        "group_by": [],
        "date_grouping": None,
        "filters_applied": [],
        "source_row_count": 2,
        "matched_row_count": 2,
        "result_row_count": 1,
        "rows": [{"row_count": 2}],
        "truncated": False,
        "row_limit": 100,
        "evidence": ["The stored dataset snapshot contains 2 rows."],
        "limitations": ["Results describe the stored snapshot."],
    }
    payload.update(overrides)
    return payload


def _explanation(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "text": "The dataset contains 2 rows.",
        "source": "ai_assisted",
        "verified": True,
        "claims": [],
    }
    payload.update(overrides)
    return payload


def _answered(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "status": "answered",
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
        "analysis": _analysis(),
        "explanation": _explanation(),
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------


def test_ask_posts_the_question_to_the_dataset_path() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        captured["body"] = request.content
        return httpx.Response(200, json=_answered())

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "how many rows?")

    assert captured["method"] == "POST"
    assert captured["path"] == f"/datasets/{DATASET_ID}/ask"
    import json

    assert json.loads(captured["body"]) == {"question": "how many rows?"}
    assert isinstance(answer, AskAnswer)
    assert answer.answered is True


def test_ask_parses_the_answered_envelope() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_answered())

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.status == "answered"
    assert answer.analysis is not None
    assert answer.analysis.operation == "count_rows"
    assert answer.analysis.matched_row_count == 2
    assert answer.analysis.rows == ({"row_count": 2},)
    assert answer.analysis.truncated is False
    assert answer.analysis.evidence == ("The stored dataset snapshot contains 2 rows.",)
    assert answer.explanation is not None
    assert answer.explanation.text == "The dataset contains 2 rows."
    assert answer.explanation.source == "ai_assisted"
    assert answer.explanation.verified is True


def test_ask_parses_the_unsupported_envelope() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"status": "unsupported", "reason_code": "ambiguous_question"}
        )

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.answered is False
    assert answer.reason_code == "ambiguous_question"
    assert answer.analysis is None


@pytest.mark.parametrize("reason", [
    "unsupported_operation",
    "ambiguous_question",
    "insufficient_dataset_context",
    "unsupported_data_type",
])
def test_every_declared_reason_code_is_accepted(reason: str) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"status": "unsupported", "reason_code": reason})

    with _client(handler) as client:
        assert client.ask_dataset(DATASET_ID, "q").reason_code == reason


def test_ask_quotes_the_dataset_id() -> None:
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["raw_path"] = request.url.raw_path.decode()
        return httpx.Response(200, json=_answered())

    with _client(handler) as client:
        client.ask_dataset("a/b", "q")

    assert captured["raw_path"] == "/datasets/a%2Fb/ask"


@pytest.mark.parametrize("question", ["", "   ", "\n\t "])
def test_ask_rejects_a_blank_question_locally(question: str) -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(200, json=_answered())

    with _client(handler) as client:
        with pytest.raises(ValueError):
            client.ask_dataset(DATASET_ID, question)

    assert calls == []


def test_ask_rejects_an_empty_dataset_id() -> None:
    with _client(lambda _r: httpx.Response(200, json=_answered())) as client:
        with pytest.raises(ValueError):
            client.ask_dataset("", "q")


def test_ask_does_not_send_an_undocumented_field() -> None:
    """``AskRequest`` sets ``extra="forbid"``; adding a field would be a 422."""

    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        import json

        captured.update(json.loads(request.content))
        return httpx.Response(200, json=_answered())

    with _client(handler) as client:
        client.ask_dataset(DATASET_ID, "how many rows?")

    assert set(captured) == {"question"}


# ---------------------------------------------------------------------------
# Malformed responses
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "payload",
    [
        [],
        "not an object",
        {},
        {"status": "pending"},
        {"status": "answered"},
        {"status": "unsupported"},
        {"status": "unsupported", "reason_code": "made_up_reason"},
        {"status": "unsupported", "reason_code": 7},
        _answered(analysis=[]),
        _answered(analysis=None),
        _answered(explanation="text"),
        _answered(explanation=None),
        _answered(explanation=_explanation(source="model")),
        _answered(explanation=_explanation(verified="yes")),
        _answered(explanation=_explanation(text="")),
        _answered(analysis=_analysis(rows="none")),
        _answered(analysis=_analysis(rows=[["a"]])),
        _answered(analysis=_analysis(filters_applied="none")),
        _answered(analysis=_analysis(filters_applied=[{"column": "a"}])),
        _answered(analysis=_analysis(truncated="false")),
        _answered(analysis=_analysis(matched_row_count=True)),
        _answered(analysis=_analysis(matched_row_count=-1)),
        _answered(analysis=_analysis(source_row_count="2")),
        _answered(analysis=_analysis(operation="")),
        _answered(analysis=_analysis(columns_used="amount")),
        _answered(analysis=_analysis(columns_used=[1])),
        _answered(analysis=_analysis(evidence=[None])),
    ],
)
def test_malformed_ask_responses_are_rejected(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_ask_rejects_a_non_json_body() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>nope</html>")

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_ask_accepts_a_result_with_no_rows() -> None:
    """The zero/zero boundary: no rows and a zero count must stay acceptable."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_answered(
                analysis=_analysis(rows=[], result_row_count=0, matched_row_count=0)
            ),
        )

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.analysis is not None
    assert answer.analysis.rows == ()
    assert answer.analysis.result_row_count == 0


def test_ask_accepts_a_matching_result_row_count() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_answered(
                analysis=_analysis(
                    result_row_count=2,
                    matched_row_count=2,
                    rows=[{"group": "a", "row_count": 1}, {"group": "b", "row_count": 1}],
                )
            ),
        )

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.analysis is not None
    assert answer.analysis.result_row_count == len(answer.analysis.rows) == 2


@pytest.mark.parametrize(
    ("result_row_count", "rows"),
    [
        (3, [{"row_count": 2}]),
        (1, [{"row_count": 1}, {"row_count": 1}]),
        (1, []),
    ],
)
def test_ask_rejects_a_result_row_count_that_does_not_match_the_rows(
    result_row_count: int, rows: list[dict[str, object]]
) -> None:
    """The count and the rows must agree; a disagreeing payload is a defect."""

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_answered(
                analysis=_analysis(result_row_count=result_row_count, rows=rows)
            ),
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE
    assert excinfo.value.detail == "analysis row count does not match the rows sent"


# ---------------------------------------------------------------------------
# Failures
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (503, "ai_disabled"),
        (502, "ai_provider_error"),
        (504, "ai_timeout"),
        (422, "ai_plan_unusable"),
        (503, "ai_capacity_reached"),
        (404, "dataset_not_found"),
        (422, "ai_request_invalid"),
        (502, "ai_response_invalid"),
        (500, "ai_planning_error"),
    ],
)
def test_ask_maps_every_declared_ai_error(status: int, code: str) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, json={"error": code, "message": "internal"})

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == status
    assert excinfo.value.code == code
    # The backend's own message text must never reach the caller.
    assert "internal" not in str(excinfo.value)


def test_ask_maps_transport_failures() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    with _client(timeout_handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")
    assert excinfo.value.kind is ErrorKind.TIMEOUT

    def refused_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    with _client(refused_handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")
    assert excinfo.value.kind is ErrorKind.UNAVAILABLE


def test_ask_is_never_retried() -> None:
    calls: list[int] = []

    def handler(_request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return httpx.Response(502, json={"error": "ai_provider_error"})

    with _client(handler) as client:
        with pytest.raises(FrontendError):
            client.ask_dataset(DATASET_ID, "q")

    assert calls == [1]


def test_ask_question_limit_matches_the_api_contract() -> None:
    """``AskRequest`` accepts at most 5000 characters."""

    assert ASK_QUESTION_MAX_CHARS == 5000


# ---------------------------------------------------------------------------
# Plan summary and date grouping
# ---------------------------------------------------------------------------


def test_ask_parses_the_value_free_plan_summary() -> None:
    plan = {
        "operation": "group_by",
        "column": None,
        "aggregations": [{"function": "sum", "column": "amount"}],
        "group_by": ["region"],
        "date_grouping": {"column": "order_date", "granularity": "month"},
        "filters": [{"column": "region", "operator": "eq"}],
        "sort": [{"column": "sum_amount", "direction": "desc"}],
        "limit": 10,
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_answered(plan=plan))

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.plan is not None
    assert answer.plan.operation == "group_by"
    assert answer.plan.aggregations == (
        AskAggregation(function="sum", column="amount"),
    )
    assert answer.plan.group_by == ("region",)
    assert answer.plan.date_grouping == AskDateGrouping(
        column="order_date", granularity="month"
    )
    assert answer.plan.filters == (AskFilter(column="region", operator="eq"),)
    assert answer.plan.sort == (
        AskSort(column="sum_amount", direction="desc"),
    )
    assert answer.plan.limit == 10


def test_ask_parses_a_count_star_aggregation() -> None:
    plan = {
        "operation": "group_by",
        "column": None,
        "aggregations": [{"function": "count", "column": None}],
        "group_by": ["region"],
        "date_grouping": None,
        "filters": [],
        "sort": [],
        "limit": 100,
    }

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_answered(plan=plan))

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.plan is not None
    assert answer.plan.aggregations[0].column is None


def test_ask_parses_the_analysis_date_grouping() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_answered(
                analysis=_analysis(
                    date_grouping={"column": "order_date", "granularity": "week"}
                )
            ),
        )

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.analysis is not None
    assert answer.analysis.date_grouping == AskDateGrouping(
        column="order_date", granularity="week"
    )


def test_ask_tolerates_a_response_without_a_plan() -> None:
    """An older backend that omits the summary must still render."""

    payload = _answered()
    del payload["plan"]

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        answer = client.ask_dataset(DATASET_ID, "q")

    assert answer.plan is None
    assert answer.analysis is not None


@pytest.mark.parametrize(
    "plan",
    [
        [],
        {"operation": "group_by"},
        {
            "operation": "group_by",
            "column": None,
            "aggregations": [{"function": "median_absolute", "column": "a"}],
            "group_by": ["a"],
            "date_grouping": None,
            "filters": [],
            "sort": [],
            "limit": 10,
        },
        {
            "operation": "group_by",
            "column": None,
            "aggregations": [{"function": "sum", "column": "a"}],
            "group_by": ["a"],
            "date_grouping": {"column": "d", "granularity": "century"},
            "filters": [],
            "sort": [],
            "limit": 10,
        },
        {
            "operation": "group_by",
            "column": None,
            "aggregations": [{"function": "sum", "column": "a"}],
            "group_by": ["a"],
            "date_grouping": None,
            "filters": [],
            "sort": [{"column": "a", "direction": "sideways"}],
            "limit": 10,
        },
        {
            "operation": "group_by",
            "column": None,
            "aggregations": [{"function": "sum", "column": "a"}],
            "group_by": ["a"],
            "date_grouping": None,
            "filters": [],
            "sort": [],
            "limit": 0,
        },
        {
            "operation": "group_by",
            "column": 7,
            "aggregations": [],
            "group_by": [],
            "date_grouping": None,
            "filters": [],
            "sort": [],
            "limit": 10,
        },
    ],
)
def test_ask_rejects_a_malformed_plan_summary(plan: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_answered(plan=plan))

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_ask_rejects_a_malformed_analysis_date_grouping() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json=_answered(analysis=_analysis(date_grouping="month"))
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.ask_dataset(DATASET_ID, "q")

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_validate_analysis_plan_posts_the_plan_and_parses_the_verdict() -> None:
    captured: dict[str, object] = {}
    plan = {"operation": "count_rows"}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "dataset_id": DATASET_ID,
                "valid": False,
                "reason": "Column 'region' is string.",
            },
        )

    with _client(handler) as client:
        verdict = client.validate_analysis_plan(DATASET_ID, plan)

    assert captured["path"] == f"/datasets/{DATASET_ID}/analysis/validate"
    assert captured["body"] == plan
    assert verdict.dataset_id == DATASET_ID
    assert verdict.valid is False
    assert verdict.reason == "Column 'region' is string."


def test_validate_analysis_plan_rejects_a_mismatched_dataset() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"dataset_id": "b" * 32, "valid": True, "reason": None},
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.validate_analysis_plan(DATASET_ID, {"operation": "count_rows"})

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


# ---------------------------------------------------------------------------
# Conversation context endpoints
# ---------------------------------------------------------------------------


def test_get_conversation_parses_bounded_turns() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(
            200,
            json={
                "dataset_id": DATASET_ID,
                "turns": [
                    {"question": "first?", "assistant": '{"operation":"sum"}'}
                ],
            },
        )

    with _client(handler) as client:
        view = client.get_conversation(DATASET_ID)

    assert captured == {
        "method": "GET",
        "path": f"/datasets/{DATASET_ID}/conversation",
    }
    assert view.dataset_id == DATASET_ID
    assert len(view.turns) == 1
    assert view.turns[0].question == "first?"


@pytest.mark.parametrize(
    "payload",
    [
        {"dataset_id": DATASET_ID, "turns": "not a list"},
        {"dataset_id": DATASET_ID, "turns": [{"question": 1, "assistant": "a"}]},
        {"dataset_id": DATASET_ID, "turns": [{"question": "q"}]},
        {"dataset_id": DATASET_ID},
        [],
    ],
)
def test_get_conversation_rejects_malformed_payloads(payload: object) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_conversation(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_get_conversation_rejects_a_dataset_mismatch() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, json={"dataset_id": "b" * 32, "turns": []}
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.get_conversation(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.INVALID_RESPONSE


def test_clear_conversation_sends_delete_and_accepts_no_content() -> None:
    captured: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["method"] = request.method
        captured["path"] = request.url.path
        return httpx.Response(204)

    with _client(handler) as client:
        client.clear_conversation(DATASET_ID)

    assert captured == {
        "method": "DELETE",
        "path": f"/datasets/{DATASET_ID}/conversation",
    }


def test_clear_conversation_maps_http_errors() -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            404,
            json={
                "error": "dataset_not_found",
                "message": "The dataset is not available.",
            },
        )

    with _client(handler) as client:
        with pytest.raises(FrontendError) as excinfo:
            client.clear_conversation(DATASET_ID)

    assert excinfo.value.kind is ErrorKind.HTTP
    assert excinfo.value.status_code == 404
