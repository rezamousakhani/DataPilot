"""Bounded explanation payload: real engine results, coordinates, and budgets.

Every ``AnalysisResult`` here is produced by the real :class:`AnalysisEngine`,
so the payload is tested against the contract it will actually receive rather
than against a hand-built approximation.
"""

from __future__ import annotations

import pandas as pd
import pytest

from datapilot.ai.context import context_size_bytes, serialize_context
from datapilot.ai.explanation_context import (
    OMISSION_AGGREGATES,
    OMISSION_BYTE_LIMIT,
    OMISSION_NONE,
    OMISSION_ROW_LIMIT,
    build_explanation_payload,
)
from datapilot.ai.explanation import explain, validate_claims
from datapilot.analysis.engine import AnalysisEngine
from datapilot.analysis.pipeline import AnalysisPipeline, PipelineStep
from datapilot.analysis.plan import MAX_RESULT_ROWS, AnalysisPlan
from datapilot.analysis.results import AnalysisResult
from datapilot.core.settings import Settings
from datapilot.schemas.explanation import (
    CellClaim,
    CountClaim,
    ExplanationDraft,
    ExtremeClaim,
)

PAYLOAD_KEYS = [
    "operation",
    "counts",
    "columns",
    "group_by",
    "date_grouping",
    "filters",
    "engine_truncated",
    "row_limit",
    "aggregates_shared",
    "rows_shared",
    "payload_truncated",
    "omission_reason",
    "rows",
]

FRAME = pd.DataFrame(
    {
        "region": ["north", "south", "north", "east", "south", "north"],
        "amount": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
        "order_date": pd.to_datetime(
            [
                "2024-01-05",
                "2024-01-20",
                "2024-02-02",
                "2024-02-11",
                "2024-03-01",
                "2024-03-15",
            ]
        ),
    }
)

UNICODE_FRAME = pd.DataFrame(
    {
        "地区": ["北方", "南方", "北方", "东方"],
        "金额": [10.0, 20.0, 30.0, 40.0],
    }
)


def run(plan: AnalysisPlan, frame: pd.DataFrame | None = None) -> AnalysisResult:
    return AnalysisEngine(Settings()).execute(
        "ds", FRAME if frame is None else frame, plan
    )


def grouped(limit: int = 3) -> AnalysisResult:
    """Three groups; ``limit=2`` makes the engine truncate the result."""

    return run(
        AnalysisPlan(
            operation="top_n",
            group_by=["region"],
            aggregations=[{"function": "sum", "column": "amount"}],
            limit=limit,
        )
    )


def truncated() -> AnalysisResult:
    """A result the engine cut: three groups, two returned."""

    result = grouped(limit=2)
    assert result.execution.truncated is True
    return result


def build(result: AnalysisResult, **kwargs: object) -> dict[str, object]:
    options: dict[str, object] = {
        "max_rows": 25,
        "max_bytes": 8192,
        "share_aggregates": True,
    }
    options.update(kwargs)
    return build_explanation_payload(result, **options)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# shape and metadata
# ---------------------------------------------------------------------------


def test_payload_reports_the_result_metadata() -> None:
    result = truncated()

    payload = build(result)

    assert payload["operation"] == "top_n"
    assert payload["counts"] == {
        "source_row_count": 6,
        "matched_row_count": 6,
        "result_row_count": 2,
    }
    assert payload["columns"] == ["region", "sum_amount"]
    assert payload["group_by"] == ["region"]
    assert payload["date_grouping"] is None
    assert payload["filters"] == []
    assert payload["row_limit"] == 2
    assert payload["engine_truncated"] is True


def test_payload_has_a_fixed_key_order() -> None:
    assert list(build(grouped()).keys()) == PAYLOAD_KEYS


def test_payload_contains_only_allowlisted_keys() -> None:
    payload = build(grouped())

    for row in payload["rows"]:  # type: ignore[union-attr]
        assert list(row.keys()) == ["row", "values"]


def test_date_grouping_is_reported_as_a_pair() -> None:
    result = run(
        AnalysisPlan(
            operation="group_by",
            date_grouping={"column": "order_date", "granularity": "month"},
            aggregations=[{"function": "sum", "column": "amount"}],
        )
    )

    payload = build(result)

    assert payload["date_grouping"] == {
        "column": "order_date",
        "granularity": "month",
    }


def test_missing_values_result_lists_its_columns() -> None:
    result = run(AnalysisPlan(operation="missing_values"))

    payload = build(result)

    assert payload["columns"] == [
        "column",
        "missing_count",
        "missing_percentage",
        "total_rows",
    ]
    assert payload["counts"]["result_row_count"] == 3


# ---------------------------------------------------------------------------
# row coordinates
# ---------------------------------------------------------------------------


def test_shared_rows_carry_their_original_index() -> None:
    result = grouped()

    payload = build(result)

    assert [row["row"] for row in payload["rows"]] == [0, 1, 2]
    for entry, original in zip(payload["rows"], result.rows):
        assert entry["values"] == original


def test_row_indices_survive_payload_truncation() -> None:
    result = grouped()

    payload = build(result, max_rows=2)

    assert [row["row"] for row in payload["rows"]] == [0, 1]
    assert payload["rows_shared"] == 2
    assert payload["payload_truncated"] is True
    assert payload["omission_reason"] == OMISSION_ROW_LIMIT


def test_an_aggregate_result_shares_its_single_row() -> None:
    result = run(AnalysisPlan(operation="sum", column="amount"))

    payload = build(result)

    assert payload["counts"]["result_row_count"] == 1
    assert payload["rows_shared"] == 1
    assert payload["rows"][0]["values"] == {"sum_amount": 210.0}
    assert payload["payload_truncated"] is False


# ---------------------------------------------------------------------------
# max_rows boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "max_rows, shared, reason",
    [
        (0, 0, OMISSION_ROW_LIMIT),
        (1, 1, OMISSION_ROW_LIMIT),
        (3, 3, OMISSION_NONE),
        (4, 3, OMISSION_NONE),
        (25, 3, OMISSION_NONE),
    ],
)
def test_max_rows_boundaries(
    max_rows: int, shared: int, reason: str
) -> None:
    payload = build(grouped(), max_rows=max_rows)

    assert payload["rows_shared"] == shared
    assert len(payload["rows"]) == shared
    assert payload["omission_reason"] == reason
    assert payload["payload_truncated"] is (shared < 3)


@pytest.mark.parametrize("max_rows", [-1, 1.5, True, "3", MAX_RESULT_ROWS + 1])
def test_max_rows_is_validated(max_rows: object) -> None:
    with pytest.raises(ValueError):
        build(grouped(), max_rows=max_rows)


# ---------------------------------------------------------------------------
# engine truncation versus payload truncation
# ---------------------------------------------------------------------------


def test_engine_truncation_is_independent_of_payload_truncation() -> None:
    result = truncated()

    complete_payload = build(result)
    partial_payload = build(result, max_rows=1)

    assert complete_payload["engine_truncated"] is True
    assert complete_payload["payload_truncated"] is False

    assert partial_payload["engine_truncated"] is True
    assert partial_payload["payload_truncated"] is True


def test_a_complete_result_reports_neither_kind_of_truncation() -> None:
    result = run(AnalysisPlan(operation="sum", column="amount"))

    payload = build(result)

    assert payload["engine_truncated"] is False
    assert payload["payload_truncated"] is False
    assert payload["omission_reason"] == OMISSION_NONE


# ---------------------------------------------------------------------------
# aggregate sharing
# ---------------------------------------------------------------------------


def test_withheld_aggregates_keep_counts_and_drop_rows() -> None:
    result = grouped()

    payload = build(result, share_aggregates=False)

    assert payload["aggregates_shared"] is False
    assert payload["rows"] == []
    assert payload["rows_shared"] == 0
    assert payload["payload_truncated"] is True
    assert payload["omission_reason"] == OMISSION_AGGREGATES
    assert payload["counts"]["result_row_count"] == 3
    assert payload["columns"] == ["region", "sum_amount"]


def test_withheld_aggregates_on_an_empty_result_is_not_truncation() -> None:
    result = run(
        AnalysisPlan(
            operation="group_by",
            group_by=["region"],
            aggregations=[{"function": "sum", "column": "amount"}],
            filters=[{"column": "amount", "operator": "gt", "value": 1000.0}],
        )
    )
    assert result.result_row_count == 0

    payload = build(result, share_aggregates=False)

    assert payload["rows"] == []
    assert payload["payload_truncated"] is False
    assert payload["omission_reason"] == OMISSION_NONE


# ---------------------------------------------------------------------------
# byte budget
# ---------------------------------------------------------------------------


def test_the_metadata_floor_is_the_smallest_returnable_payload() -> None:
    result = grouped()
    floor = build(result, max_rows=0)
    # With max_rows > 0 the true reason is byte_limit, not row_limit.
    floor["omission_reason"] = OMISSION_BYTE_LIMIT
    floor_bytes = context_size_bytes(floor)

    fitted = build(result, max_bytes=floor_bytes)
    assert context_size_bytes(fitted) == floor_bytes
    assert fitted["omission_reason"] == OMISSION_BYTE_LIMIT

    with pytest.raises(ValueError):
        build(result, max_bytes=floor_bytes - 1)


def test_the_byte_budget_drops_rows_until_the_payload_fits() -> None:
    result = grouped()
    floor_bytes = context_size_bytes(build(result, max_rows=0))

    payload = build(result, max_bytes=floor_bytes + 60)

    assert payload["omission_reason"] == OMISSION_BYTE_LIMIT
    assert payload["payload_truncated"] is True
    assert 0 < payload["rows_shared"] < 3
    assert context_size_bytes(payload) <= floor_bytes + 60


@pytest.mark.parametrize("max_bytes", [0, -5, 1.5, True, "1024"])
def test_max_bytes_is_validated(max_bytes: object) -> None:
    with pytest.raises(ValueError):
        build(grouped(), max_bytes=max_bytes)


def test_metadata_over_budget_fails_closed() -> None:
    with pytest.raises(ValueError, match="metadata"):
        build(grouped(), max_bytes=10)


def test_bytes_are_measured_in_utf8_not_characters() -> None:
    result = run(
        AnalysisPlan(
            operation="top_n",
            group_by=["地区"],
            aggregations=[{"function": "sum", "column": "金额"}],
            limit=3,
        ),
        frame=UNICODE_FRAME,
    )

    full = build(result)
    text = serialize_context(full)
    character_count = len(text)
    byte_count = context_size_bytes(full)

    assert byte_count == len(text.encode("utf-8"))
    assert byte_count > character_count

    # A budget equal to the character count cannot hold the byte count, so at
    # least one row must be dropped. Character-count accounting would fit all.
    truncated = build(result, max_bytes=character_count)
    assert context_size_bytes(truncated) <= character_count
    assert truncated["payload_truncated"] is True


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------


def test_the_payload_is_deterministic() -> None:
    result = grouped()

    serialized = {
        serialize_context(build(result)) for _ in range(25)
    }

    assert len(serialized) == 1


def test_share_aggregates_must_be_a_boolean() -> None:
    with pytest.raises(ValueError):
        build(grouped(), share_aggregates=1)


# ---------------------------------------------------------------------------
# privacy
# ---------------------------------------------------------------------------


def test_payload_excludes_sql_parameters_and_filter_values() -> None:
    result = run(
        AnalysisPlan(
            operation="sum",
            column="amount",
            filters=[{"column": "region", "operator": "eq", "value": "north"}],
        )
    )
    assert result.filters_applied[0].column == "region"

    payload = build(result)
    text = serialize_context(payload)

    assert "SELECT" not in text
    assert "north" not in text
    assert "sql" not in payload
    assert "parameter_count" not in text
    assert "dataset_id" not in payload
    assert "evidence" not in payload
    assert payload["filters"] == [
        {"index": 0, "column": "region", "operator": "eq"}
    ]


def test_filter_entries_carry_no_value_key() -> None:
    result = run(
        AnalysisPlan(
            operation="count_rows",
            filters=[{"column": "amount", "operator": "gt", "value": 5.0}],
        )
    )

    payload = build(result)

    assert list(payload["filters"][0].keys()) == ["index", "column", "operator"]


# ---------------------------------------------------------------------------
# integration seam: payload coordinates are claim coordinates
# ---------------------------------------------------------------------------


def test_payload_coordinates_author_a_valid_draft() -> None:
    result = grouped()
    payload = build(result)
    first_row = payload["rows"][0]
    column = next(iter(first_row["values"]))

    draft = ExplanationDraft(
        claims=[
            CellClaim(kind="cell", row=first_row["row"], column=column),
            CountClaim(kind="count", field="matched_row_count"),
        ]
    )

    outcome = validate_claims(draft, result)

    assert len(outcome.accepted) == 2
    assert outcome.rejections == ()


def test_a_coordinate_outside_the_result_is_rejected() -> None:
    result = grouped()
    payload = build(result, max_rows=1)
    assert payload["rows_shared"] == 1

    draft = ExplanationDraft(
        claims=[
            CellClaim(kind="cell", row=99, column="sum_amount"),
            CellClaim(kind="cell", row=0, column="not_a_column"),
        ]
    )

    outcome = validate_claims(draft, result)

    assert outcome.accepted == ()
    assert [r.reason.value for r in outcome.rejections] == [
        "row_out_of_bounds",
        "column_not_found",
    ]


def test_a_global_claim_on_a_truncated_result_needs_ordering() -> None:
    """The renderer enforces what the prompt forbids, without trusting the model."""

    result = truncated()
    draft = ExplanationDraft(
        claims=[ExtremeClaim(kind="global_max", row=0, column="sum_amount")]
    )

    outcome = validate_claims(draft, result)

    assert outcome.accepted == ()
    assert outcome.rejections[0].reason.value == "global_requires_leading_order"


# ---------------------------------------------------------------------------
# the built payload gates what a claim may cite
# ---------------------------------------------------------------------------


def test_the_built_payload_gates_a_row_it_did_not_share() -> None:
    result = grouped()
    payload = build(result, max_rows=1)
    assert payload["rows_shared"] == 1

    visible = ExplanationDraft(
        claims=[CellClaim(kind="cell", row=0, column="sum_amount")]
    )
    hidden = ExplanationDraft(
        claims=[CellClaim(kind="cell", row=2, column="sum_amount")]
    )

    assert validate_claims(visible, result, payload=payload).accepted != ()
    assert validate_claims(hidden, result, payload=payload).accepted == ()
    assert (
        validate_claims(hidden, result, payload=payload).rejections[0].reason.value
        == "row_not_in_payload"
    )


def test_the_gate_still_reads_values_from_the_original_result() -> None:
    """Exposure narrows what is citable; it never changes what a value is."""

    result = grouped()
    payload = build(result, max_rows=1)
    draft = ExplanationDraft(
        claims=[CellClaim(kind="cell", row=0, column="sum_amount")]
    )

    rendered = explain(draft, result, payload=payload)

    assert rendered.source == "ai_assisted"
    assert str(result.rows[0]["sum_amount"]).rstrip("0").rstrip(".") in rendered.text


def test_explain_falls_back_when_the_payload_never_exposed_the_row() -> None:
    result = grouped()
    payload = build(result, max_rows=1)
    draft = ExplanationDraft(
        claims=[CellClaim(kind="cell", row=2, column="sum_amount")]
    )

    rendered = explain(draft, result, payload=payload)

    assert rendered.source == "deterministic_fallback"
    assert rendered.claims == []


def test_withheld_aggregates_gate_every_row_claim() -> None:
    result = grouped()
    payload = build(result, share_aggregates=False)

    outcome = validate_claims(
        ExplanationDraft(
            claims=[CellClaim(kind="cell", row=0, column="sum_amount")]
        ),
        result,
        payload=payload,
    )

    assert outcome.accepted == ()
    assert outcome.rejections[0].reason.value == "row_not_in_payload"


def test_a_count_claim_survives_a_payload_with_no_rows() -> None:
    result = grouped()
    payload = build(result, share_aggregates=False)

    outcome = validate_claims(
        ExplanationDraft(
            claims=[CountClaim(kind="count", field="matched_row_count")]
        ),
        result,
        payload=payload,
    )

    assert outcome.accepted != ()


def test_json_surrogates_round_trip_without_coordinate_loss() -> None:
    import json

    result = grouped()
    data = result.model_dump()
    data["rows"][0]["region"] = "\ud800"
    result = AnalysisResult.model_validate(data)
    payload = build(result)
    serialized = serialize_context(payload)
    assert "\\ud800" in serialized
    assert json.loads(serialized) == payload
    assert context_size_bytes(payload) == len(serialized.encode("utf-8"))
    assert "\ud800" not in serialized


def test_byte_exhaustion_without_rows_has_the_correct_omission_reason() -> None:
    result = grouped()
    floor = build(result, max_rows=0)
    floor["omission_reason"] = OMISSION_BYTE_LIMIT
    budget = context_size_bytes(floor)
    payload = build(result, max_rows=25, max_bytes=budget)
    assert payload["rows_shared"] == 0
    assert payload["omission_reason"] == OMISSION_BYTE_LIMIT
    assert context_size_bytes(payload) == budget



# ---------------------------------------------------------------------------
# pipeline input provenance
# ---------------------------------------------------------------------------


def test_pipeline_payload_labels_intermediate_input_counts() -> None:
    result = AnalysisEngine(Settings()).execute_pipeline(
        "ds",
        FRAME,
        AnalysisPipeline(
            steps=[
                PipelineStep(
                    id="grouped",
                    input="dataset",
                    plan=AnalysisPlan(
                        operation="group_by",
                        group_by=["region"],
                        aggregations=[
                            {"function": "sum", "column": "amount"}
                        ],
                    ),
                ),
                PipelineStep(
                    id="median",
                    input="grouped",
                    plan=AnalysisPlan(
                        operation="percentile",
                        column="sum_amount",
                        percentile=50.0,
                    ),
                ),
            ]
        ),
    ).final_analysis_result("ds")

    payload = build(result)

    assert payload["operation"] == "percentile"
    assert payload["counts"] == {
        "source_row_count": 3,
        "matched_row_count": 3,
        "result_row_count": 1,
        "input_source": "grouped",
        "dataset_row_count": 6,
    }


def test_single_step_payload_counts_keep_the_existing_shape() -> None:
    payload = build(grouped())

    assert payload["counts"] == {
        "source_row_count": 6,
        "matched_row_count": 6,
        "result_row_count": 3,
    }
    assert "input_source" not in payload["counts"]
    assert "dataset_row_count" not in payload["counts"]
