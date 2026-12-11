"""Strict explanation contracts: references only, never model-supplied facts."""

from __future__ import annotations

import json

import pytest
from pydantic import TypeAdapter, ValidationError

from datapilot.schemas.explanation import (
    MAX_CLAIMS,
    CellClaim,
    Claim,
    ClaimAdapter,
    CountClaim,
    ExtremeClaim,
    ExplanationDraft,
    FilterClaim,
    RenderedExplanation,
)

VALID_CLAIMS = [
    ({"kind": "cell", "row": 0, "column": "sum_amount"}, CellClaim),
    ({"kind": "global_max", "row": 0, "column": "sum_amount"}, ExtremeClaim),
    ({"kind": "global_min", "row": 3, "column": "sum_amount"}, ExtremeClaim),
    ({"kind": "displayed_max", "row": 1, "column": "amount"}, ExtremeClaim),
    ({"kind": "displayed_min", "row": 2, "column": "order_date"}, ExtremeClaim),
    ({"kind": "count", "field": "source_row_count"}, CountClaim),
    ({"kind": "count", "field": "matched_row_count"}, CountClaim),
    ({"kind": "count", "field": "result_row_count"}, CountClaim),
    ({"kind": "filter", "index": 0}, FilterClaim),
]
#: Fields that would let the model supply a fact instead of a reference.
MODEL_SUPPLIED_FACTS = [
    "value",
    "values",
    "amount",
    "number",
    "text",
    "narrative",
    "message",
    "answer",
    "sql",
    "expression",
    "rows",
    "filter_value",
    "confidence",
]


def _draft(*claims: dict[str, object]) -> dict[str, object]:
    return {"claims": list(claims)}


def _rendered(**overrides: object) -> dict[str, object]:
    payload: dict[str, object] = {
        "text": "The dataset contains 3 rows.",
        "source": "deterministic_fallback",
        "verified": True,
        "claims": [],
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Claims
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("payload", "claim_type"), VALID_CLAIMS)
def test_every_supported_claim_is_accepted_as_its_own_type(
    payload: dict[str, object], claim_type: type
) -> None:
    claim = ClaimAdapter.validate_python(payload)

    assert type(claim) is claim_type
    assert ClaimAdapter.dump_python(claim) == payload


@pytest.mark.parametrize(("payload", "claim_type"), VALID_CLAIMS)
def test_claims_round_trip_through_json(
    payload: dict[str, object], claim_type: type
) -> None:
    draft = ExplanationDraft.model_validate_json(json.dumps(_draft(payload)))

    assert type(draft.claims[0]) is claim_type
    assert draft.model_dump(mode="json") == _draft(payload)


def test_extreme_claim_kinds_are_closed() -> None:
    accepted = {
        claim.kind
        for claim in (
            ClaimAdapter.validate_python(
                {"kind": kind, "row": 0, "column": "amount"}
            )
            for kind in ("global_max", "global_min", "displayed_max", "displayed_min")
        )
    }

    assert accepted == {
        "global_max",
        "global_min",
        "displayed_max",
        "displayed_min",
    }


@pytest.mark.parametrize(
    "kind",
    ["maximum", "minimum", "max", "min", "Cell", "cells", "", "sql", "grouping"],
)
def test_unknown_discriminators_are_rejected(kind: object) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({"kind": kind, "row": 0, "column": "amount"})


@pytest.mark.parametrize("kind", [None, 0, True, ["cell"]])
def test_discriminator_must_be_a_string_literal(kind: object) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({"kind": kind})


@pytest.mark.parametrize(
    "payload",
    [
        {"row": 0, "column": "amount"},
        {"kind": "cell", "row": 0},
        {"kind": "cell", "column": "amount"},
        {"kind": "global_max", "row": 0},
        {"kind": "global_max", "column": "amount"},
        {"kind": "count"},
        {"kind": "count", "field": "total"},
        {"kind": "filter"},
    ],
)
def test_missing_required_fields_are_rejected(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python(payload)


@pytest.mark.parametrize("field", MODEL_SUPPLIED_FACTS)
@pytest.mark.parametrize(
    "claim",
    [
        {"kind": "cell", "row": 0, "column": "amount"},
        {"kind": "global_max", "row": 0, "column": "amount"},
        {"kind": "count", "field": "result_row_count"},
        {"kind": "filter", "index": 0},
    ],
)
def test_claims_cannot_carry_facts_prose_or_code(
    field: str, claim: dict[str, object]
) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({**claim, field: "30.5"})


@pytest.mark.parametrize("field", MODEL_SUPPLIED_FACTS + ["status", "plan", "data"])
def test_draft_rejects_everything_but_claims(field: str) -> None:
    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate(
            {**_draft({"kind": "count", "field": "result_row_count"}), field: "x"}
        )


@pytest.mark.parametrize(
    "payload",
    [
        "North has the highest total at 30.5.",
        "SELECT * FROM dataset",
        "```json\n{\"claims\": []}\n```",
        {"narrative": "North leads."},
        ["cell"],
        None,
        30.5,
    ],
)
def test_prose_sql_fences_and_non_objects_are_not_drafts(payload: object) -> None:
    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate(payload)


@pytest.mark.parametrize(
    ("claim", "field", "value"),
    [
        ({"kind": "cell", "column": "amount"}, "row", "0"),
        ({"kind": "cell", "column": "amount"}, "row", 1.0),
        ({"kind": "cell", "column": "amount"}, "row", True),
        ({"kind": "cell", "row": 0}, "column", 7),
        ({"kind": "cell", "row": 0}, "column", ["amount"]),
        ({"kind": "count"}, "field", 1),
        ({"kind": "filter"}, "index", "0"),
        ({"kind": "filter"}, "index", False),
    ],
)
def test_claim_field_types_are_never_coerced(
    claim: dict[str, object], field: str, value: object
) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({**claim, field: value})


@pytest.mark.parametrize("row", [-1, 1000, 1001])
def test_row_references_are_bounded_to_possible_result_rows(row: int) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python(
            {"kind": "cell", "row": row, "column": "amount"}
        )


@pytest.mark.parametrize("index", [-1, 10, 11])
def test_filter_references_are_bounded_to_possible_filters(index: int) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({"kind": "filter", "index": index})


def test_reference_bounds_match_the_analysis_plan_limits() -> None:
    from datapilot.analysis.plan import MAX_FILTERS, MAX_RESULT_ROWS

    last_row = ClaimAdapter.validate_python(
        {"kind": "cell", "row": MAX_RESULT_ROWS - 1, "column": "amount"}
    )
    last_filter = ClaimAdapter.validate_python(
        {"kind": "filter", "index": MAX_FILTERS - 1}
    )

    assert last_row.row == MAX_RESULT_ROWS - 1
    assert last_filter.index == MAX_FILTERS - 1


@pytest.mark.parametrize("column", ["", "   ", "\t", " \n ", "bad\nname", "bad\x7fname"])
def test_column_references_reject_blank_and_control_characters(column: str) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({"kind": "cell", "row": 0, "column": column})


@pytest.mark.parametrize(
    "claim",
    [
        {"kind": "cell", "row": 0},
        {"kind": "global_max", "row": 0},
        {"kind": "displayed_min", "row": 0},
    ],
)
def test_column_references_accept_the_longest_output_aliases(
    claim: dict[str, object],
) -> None:
    # The longest alias the plan schema can produce is count_distinct_<column>
    # with a 128-character source column (143 characters), or a date alias.
    longest_aggregate_alias = "count_distinct_" + "c" * 128
    longest_date_alias = "d" * 128 + "_quarter"
    limit = 256

    assert len(longest_aggregate_alias) == 143
    assert len(longest_date_alias) == 136

    for column in (longest_aggregate_alias, longest_date_alias, "a" * limit):
        validated = ClaimAdapter.validate_python({**claim, "column": column})

        assert validated.column == column  # type: ignore[attr-defined]


@pytest.mark.parametrize("column", ["a" * 128, "sum_amount", "count", "order_date_month"])
def test_result_output_names_are_valid_column_references(column: str) -> None:
    claim = ClaimAdapter.validate_python(
        {"kind": "displayed_max", "row": 0, "column": column}
    )

    assert claim.column == column  # type: ignore[attr-defined]


@pytest.mark.parametrize("column", ["a" * 257, "a" * 400])
def test_column_references_over_256_characters_are_rejected(column: str) -> None:
    assert len(column) > 256

    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({"kind": "cell", "row": 0, "column": column})


@pytest.mark.parametrize("column", [1, None, True, ["sum_amount"], b"sum_amount"])
def test_column_references_must_be_strings(column: object) -> None:
    with pytest.raises(ValidationError):
        ClaimAdapter.validate_python({"kind": "cell", "row": 0, "column": column})


def test_source_column_contract_is_unchanged() -> None:
    from datapilot.analysis.plan import ColumnName
    from pydantic import TypeAdapter

    # The plan's own column limit is still 128 characters.
    with pytest.raises(ValidationError):
        TypeAdapter(ColumnName).validate_python("c" * 129)


def test_column_reference_bound_is_independent_of_the_plan_contract() -> None:
    from datapilot.schemas.explanation import MAX_RESULT_COLUMN_CHARS

    assert MAX_RESULT_COLUMN_CHARS == 256


# ---------------------------------------------------------------------------
# Draft size
# ---------------------------------------------------------------------------


def test_draft_accepts_the_maximum_number_of_claims() -> None:
    claim = {"kind": "filter", "index": 0}

    draft = ExplanationDraft.model_validate(_draft(*([claim] * MAX_CLAIMS)))

    assert len(draft.claims) == MAX_CLAIMS


def test_an_empty_draft_is_not_an_explanation() -> None:
    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate({"claims": []})


def test_draft_rejects_more_than_the_maximum_number_of_claims() -> None:
    claim = {"kind": "filter", "index": 0}

    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate(_draft(*([claim] * (MAX_CLAIMS + 1))))


def test_draft_claims_must_be_a_list() -> None:
    with pytest.raises(ValidationError):
        ExplanationDraft.model_validate(
            {"claims": {"kind": "filter", "index": 0}}
        )


# ---------------------------------------------------------------------------
# Rendered explanation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("source", "claims"),
    [
        (
            "ai_assisted",
            [{"kind": "cell", "row": 0, "column": "sum_amount"}],
        ),
        ("deterministic_fallback", []),
    ],
)
def test_both_explanation_sources_are_representable(
    source: str, claims: list[dict[str, object]]
) -> None:
    rendered = RenderedExplanation.model_validate(
        _rendered(source=source, claims=claims)
    )

    assert rendered.verified is True
    assert rendered.source == source
    assert len(rendered.claims) == len(claims)


@pytest.mark.parametrize("source", ["ai", "model", "deterministic", "fallback", "", None, 1])
def test_unknown_explanation_sources_are_rejected(source: object) -> None:
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(
            _rendered(source=source, claims=[{"kind": "filter", "index": 0}])
        )


@pytest.mark.parametrize("verified", [False, 0, 1, "true", "yes", None])
def test_an_explanation_cannot_be_marked_unverified_or_coerced(
    verified: object,
) -> None:
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(_rendered(verified=verified))


def test_ai_assisted_explanations_must_rest_on_validated_claims() -> None:
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(
            _rendered(source="ai_assisted", claims=[])
        )


def test_a_deterministic_fallback_must_not_carry_model_claims() -> None:
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(
            _rendered(
                source="deterministic_fallback",
                claims=[{"kind": "count", "field": "result_row_count"}],
            )
        )


@pytest.mark.parametrize("text", ["", "   ", "\n\t"])
def test_blank_explanation_text_is_rejected(text: str) -> None:
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(_rendered(text=text))


def test_explanation_text_is_bounded() -> None:
    from datapilot.schemas.explanation import MAX_EXPLANATION_TEXT_CHARS

    RenderedExplanation.model_validate(_rendered(text="a" * MAX_EXPLANATION_TEXT_CHARS))
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(
            _rendered(text="a" * (MAX_EXPLANATION_TEXT_CHARS + 1))
        )


@pytest.mark.parametrize(
    "field", [name for name in MODEL_SUPPLIED_FACTS if name != "text"] + ["result", "dataset_id"]
)
def test_rendered_explanations_reject_unknown_fields(field: str) -> None:
    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(
            _rendered(**{field: "30.5"})
        )


def test_rendered_explanations_do_not_accept_model_text_as_verified() -> None:
    # A draft's shape has no source or verification, so model output can never
    # be passed off as a rendered explanation without the application's fields.
    draft = ExplanationDraft.model_validate(
        _draft({"kind": "count", "field": "result_row_count"})
    )

    with pytest.raises(ValidationError):
        RenderedExplanation.model_validate(draft.model_dump())


def test_rendered_explanation_round_trips_through_json() -> None:
    payload = _rendered(
        text="3 rows were returned.",
        source="ai_assisted",
        claims=[{"kind": "count", "field": "result_row_count"}],
    )

    rendered = RenderedExplanation.model_validate_json(json.dumps(payload))

    assert rendered.model_dump(mode="json") == payload
    assert json.loads(rendered.model_dump_json()) == payload


# ---------------------------------------------------------------------------
# JSON schema compatibility
# ---------------------------------------------------------------------------


def test_claim_union_publishes_a_discriminated_json_schema() -> None:
    schema = TypeAdapter(Claim).json_schema()

    assert schema["discriminator"]["propertyName"] == "kind"
    mapping = schema["discriminator"]["mapping"]
    assert set(mapping) == {
        "cell",
        "global_max",
        "global_min",
        "displayed_max",
        "displayed_min",
        "count",
        "filter",
    }
    for reference in mapping.values():
        definition = schema["$defs"][reference.split("/")[-1]]
        assert definition["additionalProperties"] is False
        assert definition["type"] == "object"


def test_no_claim_schema_exposes_a_free_form_or_numeric_field() -> None:
    schema = TypeAdapter(Claim).json_schema()
    allowed = {
        "CellClaim": {"kind", "row", "column"},
        "ExtremeClaim": {"kind", "row", "column"},
        "CountClaim": {"kind", "field"},
        "FilterClaim": {"kind", "index"},
    }

    assert set(schema["$defs"]) == set(allowed)
    for name, definition in schema["$defs"].items():
        assert set(definition["properties"]) == allowed[name]


def test_draft_and_rendered_schemas_are_strict_objects() -> None:
    draft = ExplanationDraft.model_json_schema()
    rendered = RenderedExplanation.model_json_schema()

    assert draft["additionalProperties"] is False
    assert set(draft["properties"]) == {"claims"}
    assert rendered["additionalProperties"] is False
    assert set(rendered["properties"]) == {"text", "source", "verified", "claims"}
    assert rendered["properties"]["source"]["enum"] == [
        "ai_assisted",
        "deterministic_fallback",
    ]
    assert rendered["properties"]["verified"]["type"] == "boolean"


def test_contract_module_stays_free_of_provider_and_engine_imports() -> None:
    import ast
    from pathlib import Path

    import datapilot.schemas.explanation as module

    source = Path(module.__file__).read_text(encoding="utf-8")
    imported = {
        node.module
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.ImportFrom) and node.module
    }

    assert imported <= {"__future__", "typing", "pydantic", "datapilot.analysis.plan"}
