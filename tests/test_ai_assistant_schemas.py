"""Strict planning envelope contracts for the AI assistant."""

from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from datapilot.analysis.plan import AnalysisPlan
from datapilot.schemas.assistant import (
    PlanEnvelope,
    PlanEnvelopeAdapter,
    PlannedEnvelope,
    UnsupportedEnvelope,
)

VALID_PLAN = {"operation": "count_rows"}
REASON_CODES = [
    "unsupported_operation",
    "ambiguous_question",
    "insufficient_dataset_context",
    "unsupported_data_type",
]
FORBIDDEN_ENVELOPE_FIELDS = [
    "message",
    "explanation",
    "confidence",
    "sql",
    "code",
    "debug",
    "metadata",
]


# ---------------------------------------------------------------------------
# PlannedEnvelope
# ---------------------------------------------------------------------------


def test_valid_planned_envelope_uses_the_existing_plan_model() -> None:
    envelope = PlannedEnvelope.model_validate(
        {"status": "planned", "plan": VALID_PLAN}
    )

    assert isinstance(envelope.plan, AnalysisPlan)
    assert envelope.plan.operation == "count_rows"


@pytest.mark.parametrize(
    "plan",
    [
        {"operation": "drop_everything"},
        {"operation": "count_rows", "limit": 0},
        {"operation": "count_rows", "limit": 1001},
        {"operation": "count_rows", "sql": "SELECT 1"},
        {"operation": "sum"},
        {"operation": "group_by", "group_by": ["region"], "aggregations": []},
        {"operation": "count_rows", "limit": "10"},
    ],
)
def test_planned_envelope_preserves_plan_constraints(plan: object) -> None:
    with pytest.raises(ValidationError):
        PlannedEnvelope.model_validate({"status": "planned", "plan": plan})


def test_planned_envelope_requires_a_plan() -> None:
    with pytest.raises(ValidationError):
        PlannedEnvelope.model_validate({"status": "planned"})


@pytest.mark.parametrize("field", FORBIDDEN_ENVELOPE_FIELDS)
def test_planned_envelope_rejects_extra_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        PlannedEnvelope.model_validate(
            {"status": "planned", "plan": VALID_PLAN, field: "anything"}
        )


def test_planned_envelope_rejects_wrong_status() -> None:
    with pytest.raises(ValidationError):
        PlannedEnvelope.model_validate(
            {"status": "unsupported", "plan": VALID_PLAN}
        )


# ---------------------------------------------------------------------------
# UnsupportedEnvelope
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("reason_code", REASON_CODES)
def test_each_supported_reason_code_is_accepted(reason_code: str) -> None:
    envelope = UnsupportedEnvelope.model_validate(
        {"status": "unsupported", "reason_code": reason_code}
    )

    assert envelope.reason_code == reason_code


@pytest.mark.parametrize(
    "reason_code",
    [
        "unsupported",
        "because the question is hard",
        "AMBIGUOUS_QUESTION",
        1,
        None,
    ],
)
def test_unknown_or_free_form_reason_codes_are_rejected(
    reason_code: object,
) -> None:
    with pytest.raises(ValidationError):
        UnsupportedEnvelope.model_validate(
            {"status": "unsupported", "reason_code": reason_code}
        )


def test_unsupported_envelope_requires_a_reason_code() -> None:
    with pytest.raises(ValidationError):
        UnsupportedEnvelope.model_validate({"status": "unsupported"})


def test_unsupported_envelope_requires_a_status() -> None:
    with pytest.raises(ValidationError):
        UnsupportedEnvelope.model_validate(
            {"reason_code": "ambiguous_question"}
        )


@pytest.mark.parametrize("field", FORBIDDEN_ENVELOPE_FIELDS + ["reason"])
def test_unsupported_envelope_rejects_extra_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        UnsupportedEnvelope.model_validate(
            {
                "status": "unsupported",
                "reason_code": "ambiguous_question",
                field: "free-form text",
            }
        )


def test_unsupported_envelope_rejects_wrong_status() -> None:
    with pytest.raises(ValidationError):
        UnsupportedEnvelope.model_validate(
            {"status": "planned", "reason_code": "ambiguous_question"}
        )


# ---------------------------------------------------------------------------
# Discriminated union
# ---------------------------------------------------------------------------


def test_type_adapter_validates_both_variants() -> None:
    adapter = TypeAdapter(PlanEnvelope)

    planned = adapter.validate_python({"status": "planned", "plan": VALID_PLAN})
    unsupported = adapter.validate_python(
        {"status": "unsupported", "reason_code": "ambiguous_question"}
    )

    assert isinstance(planned, PlannedEnvelope)
    assert isinstance(unsupported, UnsupportedEnvelope)


def test_module_adapter_validates_both_variants() -> None:
    planned = PlanEnvelopeAdapter.validate_python(
        {"status": "planned", "plan": VALID_PLAN}
    )
    unsupported = PlanEnvelopeAdapter.validate_python(
        {"status": "unsupported", "reason_code": "insufficient_dataset_context"}
    )

    assert isinstance(planned, PlannedEnvelope)
    assert isinstance(unsupported, UnsupportedEnvelope)


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"plan": VALID_PLAN},
        {"status": "other", "plan": VALID_PLAN},
        {"status": None, "plan": VALID_PLAN},
    ],
)
def test_union_rejects_missing_or_unknown_status(payload: object) -> None:
    with pytest.raises(ValidationError):
        PlanEnvelopeAdapter.validate_python(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"status": "planned"},
        {"status": "planned", "plan": {"operation": "drop_everything"}},
        {"status": "unsupported"},
        {"status": "unsupported", "reason_code": "not-a-code"},
    ],
)
def test_union_rejects_invalid_variant_payloads(payload: object) -> None:
    with pytest.raises(ValidationError):
        PlanEnvelopeAdapter.validate_python(payload)


@pytest.mark.parametrize(
    "payload",
    [
        {"status": 1, "plan": VALID_PLAN},
        {"status": "PLANNED", "plan": VALID_PLAN},
        {"status": "planned", "plan": {**VALID_PLAN, "operation": 1}},
        {"status": "unsupported", "reason_code": 1},
        {"status": "unsupported", "reason_code": "AMBIGUOUS_QUESTION"},
    ],
)
def test_union_does_not_coerce_values(payload: object) -> None:
    with pytest.raises(ValidationError):
        PlanEnvelopeAdapter.validate_python(payload)


def test_union_rejects_extra_envelope_fields() -> None:
    with pytest.raises(ValidationError):
        PlanEnvelopeAdapter.validate_python(
            {"status": "planned", "plan": VALID_PLAN, "confidence": 0.9}
        )
