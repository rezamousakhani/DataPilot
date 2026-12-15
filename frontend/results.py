"""Presentation of one answered ``/ask`` result.

Everything rendered here was computed by the backend. The module decides
*layout*, never values: it does not aggregate, rank, sort, or fill anything,
and a missing cell stays missing instead of being replaced with a made-up
token.

The same renderer serves the run that received the answer and every later
rerun, so a chart or a caption survives a widget interaction without the
question being sent again.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import streamlit as st

from frontend.api_client import (
    AskAggregation,
    AskAnalysis,
    AskAnswer,
    AskPlanSummary,
    DatasetSchema,
    DeterministicAnalysis,
)
from frontend.charts import ChartKind, plan_chart, result_columns
from frontend.export import analysis_csv_bytes, result_csv_filename

#: Why an answer is not a model-written explanation. The distinction matters:
#: a fallback is still verified, but no model claim contributed to it.
_SOURCE_CAPTIONS = {
    "ai_assisted": "Explanation written by the AI from the verified result below.",
    "deterministic_fallback": (
        "Explanation rendered deterministically from the verified result."
    ),
}

#: Shown instead of a raw reason code, in the user's terms.
REASON_MESSAGES = {
    "unsupported_operation": (
        "That kind of question is outside what DataPilot can compute. Try "
        "counting, averaging, grouping, or filtering the columns in this dataset."
    ),
    "ambiguous_question": (
        "The question is ambiguous. Name the column and the measure you want, "
        "for example: \"what is the average amount by region?\""
    ),
    "insufficient_dataset_context": (
        "This dataset does not have the columns or rows needed to answer that. "
        "Check the Explorer page to see what it contains."
    ),
    "unsupported_data_type": (
        "That question needs a kind of data this dataset does not contain."
    ),
}


def _text_columns(
    rows: tuple[dict[str, Any], ...],
    columns: tuple[str, ...],
) -> list[str]:
    """Columns whose every present value is text, for a bounded cell width."""

    bounded: list[str] = []
    for name in columns:
        values = [row.get(name) for row in rows if row.get(name) is not None]
        if values and all(isinstance(value, str) for value in values):
            bounded.append(name)
    return bounded


def _has_missing(rows: tuple[dict[str, Any], ...], columns: tuple[str, ...]) -> bool:
    return any(row.get(name) is None for row in rows for name in columns)


def _render_table(analysis: AskAnalysis) -> None:
    columns = result_columns(analysis.rows)
    table = [
        {name: row.get(name) for name in columns} for row in analysis.rows
    ]
    # Long text is bounded to a readable column width; the value itself is
    # untouched and remains available in the cell's own tooltip/expansion.
    config = {
        name: st.column_config.TextColumn(width="medium")
        for name in _text_columns(analysis.rows, columns)
    }
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config=config or None,
    )
    if _has_missing(analysis.rows, columns):
        st.caption("Blank cells are missing values reported by the backend.")


def _render_chart(analysis: AskAnalysis, schema: DatasetSchema | None) -> None:
    """Draw at most one chart, or say why none is drawn."""

    try:
        plan = plan_chart(analysis, None if schema is None else schema.kinds)
    except Exception:
        # Charting is a presentation aid; a shape it cannot handle must never
        # take the verified result down with it.
        st.caption("A chart could not be drawn for this result.")
        return

    if plan.spec is None:
        if plan.note is not None:
            st.caption(plan.note)
        return

    spec = plan.spec
    records = [dict(record) for record in spec.records]
    if spec.kind is ChartKind.LINE:
        st.line_chart(
            records,
            x=spec.x_field,
            y=spec.y_field,
            x_label=spec.x_label,
            y_label=spec.y_label,
            alt=spec.title,
        )
    else:
        # ``sort=False`` keeps the backend's row order: re-sorting would
        # silently re-rank a top-N result.
        st.bar_chart(
            records,
            x=spec.x_field,
            y=spec.y_field,
            x_label=spec.x_label,
            y_label=spec.y_label,
            sort=False,
            alt=spec.title,
        )
    if plan.note is not None:
        st.caption(plan.note)


def _aggregation_label(aggregation: AskAggregation) -> str:
    if aggregation.column is None:
        return f"{aggregation.function} of rows"
    return f"{aggregation.function} of {aggregation.column}"


def _render_scope(
    analysis: AskAnalysis,
    plan: AskPlanSummary | None,
) -> None:
    """Show the plan facts the result depends on, in the user's terms."""

    if analysis.group_by:
        st.caption("Grouped by: " + ", ".join(analysis.group_by))
    if analysis.date_grouping is not None:
        st.caption(
            f"Date grouping: {analysis.date_grouping.column} by "
            f"{analysis.date_grouping.granularity}"
        )
    if plan is not None and plan.aggregations:
        st.caption(
            "Aggregations: "
            + ", ".join(_aggregation_label(item) for item in plan.aggregations)
        )
    if analysis.filters_applied:
        st.caption(
            "Filters: "
            + ", ".join(
                f"{item.column} {item.operator}"
                for item in analysis.filters_applied
            )
        )
    if plan is not None and plan.sort:
        st.caption(
            "Sorted by: "
            + ", ".join(f"{item.column} {item.direction}" for item in plan.sort)
        )


def _render_evidence(analysis: AskAnalysis) -> None:
    with st.expander("How this was computed"):
        if analysis.evidence:
            for item in analysis.evidence:
                st.write(f"- {item}")
        else:
            st.write("The backend did not record computation evidence.")
        if analysis.limitations:
            st.write("Limitations:")
            for item in analysis.limitations:
                st.write(f"- {item}")


def _render_download(
    analysis: AskAnalysis,
    dataset_filename: str | None,
) -> None:
    """Offer the verified rows as CSV without calling the backend again."""

    if not analysis.rows:
        return
    data = analysis_csv_bytes(analysis)
    if not data:
        return
    st.download_button(
        "Download result as CSV",
        data=data,
        file_name=result_csv_filename(dataset_filename),
        mime="text/csv",
        help="The rows shown above, exactly as the backend returned them.",
    )


def _render_result_body(
    analysis: AskAnalysis,
    *,
    schema: DatasetSchema | None,
    dataset_filename: str | None,
) -> None:
    """The shared result surface: metrics, rows, chart, download, scope."""

    metrics = st.columns(3)
    metrics[0].metric("Matched rows", f"{analysis.matched_row_count:,}")
    metrics[1].metric("Result rows", f"{analysis.result_row_count:,}")
    metrics[2].metric("Operation", analysis.operation)

    st.subheader("Verified result")
    if analysis.rows:
        _render_table(analysis)
        _render_chart(analysis, schema)
        if analysis.truncated:
            st.caption(f"Showing the first {analysis.row_limit:,} result rows.")
        _render_download(analysis, dataset_filename)
    else:
        st.info("The analysis produced no rows.")


def render_result(
    answer: AskAnswer,
    *,
    question: str | None = None,
    schema: DatasetSchema | None = None,
    dataset_filename: str | None = None,
) -> None:
    """Render one answered or refused envelope."""

    if not answer.answered:
        st.warning(
            REASON_MESSAGES.get(
                answer.reason_code or "",
                "The backend could not answer that question about this dataset.",
            )
        )
        return

    analysis = answer.analysis
    explanation = answer.explanation
    if analysis is None or explanation is None:
        # Defensive: from_payload already requires both on an answered envelope.
        st.error("The backend returned an incomplete answer.")
        return

    if question:
        st.caption(f"Question: {question}")

    st.subheader("Answer")
    st.write(explanation.text)
    st.caption(
        _SOURCE_CAPTIONS.get(
            explanation.source,
            "Explanation rendered from the verified result.",
        )
    )

    _render_result_body(
        analysis, schema=schema, dataset_filename=dataset_filename
    )
    _render_scope(analysis, answer.plan)
    _render_evidence(analysis)


def render_deterministic_result(
    result: DeterministicAnalysis,
    *,
    question: str | None = None,
    plan: Mapping[str, Any] | None = None,
    schema: DatasetSchema | None = None,
    dataset_filename: str | None = None,
) -> None:
    """Render one deterministic demo run, clearly labelled as not AI-written.

    The result comes from ``POST /datasets/{id}/analysis``: a fixed, validated
    plan executed by the backend engine. No explanation text is invented; the
    plan and generated SQL are shown so the computation can be inspected.
    """

    analysis = result.analysis
    if question:
        st.caption(f"Question: {question}")

    st.subheader("Deterministic demo result")
    st.info(
        "Deterministic Demo — computed by the backend analysis engine from a "
        "fixed, validated plan. No language model was used and no AI "
        "explanation is attached."
    )

    _render_result_body(
        analysis, schema=schema, dataset_filename=dataset_filename
    )
    _render_scope(analysis, None)
    _render_evidence(analysis)

    with st.expander("Plan and computation"):
        st.caption(
            "The exact plan sent to POST /datasets/{id}/analysis. The backend "
            "validates it against the dataset before executing it."
        )
        if plan is not None:
            st.json(dict(plan))
        st.caption(
            "Generated SQL. Filter values are bound as parameters and never "
            "appear in the statement."
        )
        st.code(result.execution.sql, language="sql")
        st.caption(
            f"Engine: {result.execution.engine} · "
            f"Parameters: {result.execution.parameter_count} · "
            f"Duration: {result.execution.duration_ms:.1f} ms · "
            f"Row limit: {result.execution.row_limit}"
        )


__all__ = [
    "REASON_MESSAGES",
    "render_deterministic_result",
    "render_result",
]
