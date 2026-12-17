"""Data Preparation workspace: quality, plan building, preview, and apply.

Presentation only. Every count, row, and effect on this page comes from the
backend; the module assembles request payloads and renders responses. It never
transforms data, never recomputes a metric, and never decides whether a plan is
valid for a dataset — the backend owns all of that.

Preview and Apply are deliberately separate actions. Preview is read-only and
labelled as such; Apply needs an explicit confirmation, and it never switches the
active dataset on its own.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import streamlit as st

from frontend import navigation
from frontend import prepare
from frontend import sample_guidance as sample_guidance_module
from frontend import state as state_module
from frontend.api_client import (
    PREVIEW_DEFAULT_LIMIT,
    PREVIEW_MAX_LIMIT,
    PREVIEW_MIN_LIMIT,
    ApiClient,
    ColumnQuality,
    DatasetMetadata,
    DatasetSchema,
    DatasetVersion,
    DatasetVersions,
    PreparationApplyResult,
    PreparationPreview,
    PreparationProposal,
    QualityReport,
)
from frontend.errors import ErrorKind, FrontendError, describe_api_error

#: Row counts offered for the preparation preview. All sit inside the
#: endpoint's ``ge=1, le=100`` range, so none can be rejected for its own limit.
PREVIEW_LIMIT_OPTIONS: tuple[int, ...] = (10, 20, 50, 100)

_STATUS_APPLYING = "applying"
_STATUS_APPLIED = "applied"
_STATUS_CONFLICT = "conflict"
_STATUS_UNCERTAIN = "uncertain"
_STATUS_FAILED = "failed"

_ADD_KIND_KEY = f"{state_module.STATE_PREFIX}prepare_add_kind"
_ADD_BUTTON_KEY = f"{state_module.STATE_PREFIX}prepare_add_button"
_PREVIEW_BUTTON_KEY = f"{state_module.STATE_PREFIX}prepare_preview_button"
_APPLY_BUTTON_KEY = f"{state_module.STATE_PREFIX}prepare_apply_button"
_CONFIRM_KEY = f"{state_module.STATE_PREFIX}prepare_confirm_box"
_REFRESH_KEY = f"{state_module.STATE_PREFIX}prepare_refresh_button"
_AI_QUESTION_KEY = f"{state_module.STATE_PREFIX}prepare_ai_question"
_AI_PROPOSE_KEY = f"{state_module.STATE_PREFIX}prepare_ai_propose"
_AI_REFINE_KEY = f"{state_module.STATE_PREFIX}prepare_ai_refine"
_AI_USE_KEY = f"{state_module.STATE_PREFIX}prepare_ai_use"
_AI_APPEND_KEY = f"{state_module.STATE_PREFIX}prepare_ai_append"
_AI_DISMISS_KEY = f"{state_module.STATE_PREFIX}prepare_ai_dismiss"
_EDIT_PREFIX = f"{state_module.STATE_PREFIX}prepare_edit."
_AI_REASON_MESSAGES: dict[str, str] = {
    "unsupported_operation": "The AI could not map that request to a supported preparation operation.",
    "ambiguous_question": "The request is ambiguous. Add the column, value, or rule you want.",
    "insufficient_dataset_context": "A referenced column is not available in this dataset.",
    "unsupported_data_type": "That operation or value does not fit the column type.",
}


# ---------------------------------------------------------------------------
# Backend reads
# ---------------------------------------------------------------------------


def _quality(dataset_id: str, *, refresh: bool) -> QualityReport | None:
    """Return the quality report, fetching it at most once per dataset.

    Profiling is not free, so a rerun reuses the report already in session state
    unless the user asks for a refresh.
    """

    cached = st.session_state.get(state_module.PREPARE_QUALITY)
    if (
        not refresh
        and isinstance(cached, dict)
        and cached.get("dataset_id") == dataset_id
        and isinstance(cached.get("report"), QualityReport)
    ):
        return cached["report"]

    try:
        with ApiClient() as client:
            report = client.get_quality(dataset_id)
    except FrontendError as error:
        st.error(describe_api_error(error))
        return None

    st.session_state[state_module.PREPARE_QUALITY] = {
        "dataset_id": dataset_id,
        "report": report,
    }
    return report


def _schema(dataset_id: str) -> DatasetSchema | None:
    """Return the column allowlist, reusing the one the Explorer may have cached."""

    cached = state_module.cached_schema(dataset_id)
    if isinstance(cached, DatasetSchema):
        return cached

    try:
        with ApiClient() as client:
            schema = client.get_schema(dataset_id)
    except FrontendError as error:
        st.error(describe_api_error(error))
        return None

    st.session_state[state_module.DATASET_SCHEMA] = schema
    return schema


def _clear_prepare_widget_keys() -> None:
    """Drop transient preparation widgets tied to one dataset's plan."""

    for key in list(st.session_state.keys()):
        if isinstance(key, str) and (
            key.startswith(_EDIT_PREFIX) or key == _AI_QUESTION_KEY
        ):
            st.session_state.pop(key, None)


def _reset_preparation() -> None:
    """Drop everything tied to one dataset's plan."""

    st.session_state[state_module.PREPARE_PLAN] = []
    st.session_state[state_module.PREPARE_QUALITY] = None
    st.session_state[state_module.PREPARE_PREVIEW] = None
    st.session_state[state_module.PREPARE_ATTEMPT] = None
    st.session_state[state_module.PREPARE_STATUS] = "idle"
    st.session_state[state_module.PREPARE_RESULT] = None
    st.session_state[state_module.PREPARE_ERROR] = None
    st.session_state[state_module.PREPARE_AI_PROPOSAL] = None
    st.session_state[state_module.PREPARE_AI_ERROR] = None
    st.session_state[state_module.PREPARE_EDIT_INDEX] = None
    st.session_state[state_module.PREPARE_VERSIONS] = None
    _clear_prepare_widget_keys()


def _operations() -> list[dict[str, Any]]:
    stored = st.session_state.get(state_module.PREPARE_PLAN)
    if not isinstance(stored, list):
        return []
    return [operation for operation in stored if isinstance(operation, dict)]


def _stored_preview(
    dataset_id: str,
) -> tuple[PreparationPreview, dict[str, Any]] | None:
    stored = st.session_state.get(state_module.PREPARE_PREVIEW)
    if not isinstance(stored, dict):
        return None
    preview = stored.get("preview")
    plan = stored.get("plan")
    if not isinstance(preview, PreparationPreview) or not isinstance(plan, dict):
        return None
    if stored.get("dataset_id") != dataset_id:
        return None
    return preview, plan


def _current_plan() -> dict[str, Any]:
    """Build the payload for the plan as it stands right now."""

    return prepare.build_plan(_operations())


# ---------------------------------------------------------------------------
# Quality panel
# ---------------------------------------------------------------------------


def _display_value(value: object) -> str:
    """Render one returned scalar readably for a summary cell."""

    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "—"
    return str(value)


def _numeric_summary_rows(columns: tuple[ColumnQuality, ...]) -> list[dict[str, Any]]:
    """One row per numeric column, from the backend's own statistics."""

    rows: list[dict[str, Any]] = []
    for column in columns:
        statistics = column.numeric_statistics
        if statistics is None:
            continue
        outliers = column.outlier_summary
        rows.append(
            {
                "Column": column.name,
                "Min": statistics.minimum,
                "Mean": statistics.mean,
                "Median": statistics.median,
                "Max": statistics.maximum,
                "Std dev": statistics.standard_deviation,
                "Outliers": None if outliers is None else outliers.count,
                "Lower bound": None if outliers is None else outliers.lower_bound,
                "Upper bound": None if outliers is None else outliers.upper_bound,
            }
        )
    return rows


def _categorical_summary_rows(
    columns: tuple[ColumnQuality, ...],
) -> list[dict[str, Any]]:
    """One row per categorical column with its distinct count and top values."""

    rows: list[dict[str, Any]] = []
    for column in columns:
        statistics = column.categorical_statistics
        if statistics is None:
            continue
        frequent = ", ".join(
            f"{_display_value(item.value)} ({item.count})"
            for item in statistics.most_frequent_values
        )
        rows.append(
            {
                "Column": column.name,
                "Distinct values": statistics.unique_count,
                "Most frequent values": frequent or "—",
            }
        )
    return rows


def _render_numeric_summaries(columns: tuple[ColumnQuality, ...]) -> None:
    rows = _numeric_summary_rows(columns)
    if not rows:
        return
    with st.expander(f"Numeric summaries ({len(rows)} columns)"):
        st.caption(
            "Descriptive statistics reported by the backend profiling pass. "
            "Outliers are values outside the interquartile bounds the backend "
            "computed."
        )
        number_format = st.column_config.NumberColumn(format="%.2f")
        st.dataframe(
            rows,
            hide_index=True,
            column_config={
                name: number_format
                for name in (
                    "Min",
                    "Mean",
                    "Median",
                    "Max",
                    "Std dev",
                    "Lower bound",
                    "Upper bound",
                )
            },
        )


def _render_categorical_summaries(columns: tuple[ColumnQuality, ...]) -> None:
    rows = _categorical_summary_rows(columns)
    if not rows:
        return
    with st.expander(f"Categorical summaries ({len(rows)} columns)"):
        st.caption(
            "Distinct value counts and the most frequent values the backend "
            "reported for non-numeric columns."
        )
        st.dataframe(rows, hide_index=True)


def _render_correlation(report: QualityReport) -> None:
    correlation = report.correlation
    if not correlation.available or not correlation.matrix:
        st.caption(
            "Correlation is not available: it needs at least two numeric "
            "columns with variance."
        )
        return
    with st.expander(f"Correlation matrix ({len(correlation.columns)} columns)"):
        if correlation.truncated:
            st.caption(
                f"The backend bounded the matrix to the first "
                f"{len(correlation.columns)} numeric columns."
            )
        # The row label must never share a key with a dataset column: a column
        # literally named "Column" would otherwise overwrite the label cell.
        label_key = "Column"
        suffix = 2
        while label_key in correlation.columns:
            label_key = f"Column ({suffix})"
            suffix += 1
        table = [
            {
                label_key: row_name,
                **{
                    column_name: correlation.matrix.get(row_name, {}).get(
                        column_name
                    )
                    for column_name in correlation.columns
                },
            }
            for row_name in correlation.columns
        ]
        number_format = st.column_config.NumberColumn(format="%.2f")
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                name: number_format for name in correlation.columns
            },
        )
        st.caption(
            "Correlation values reported by the backend. Blank cells are "
            "pairs the backend could not compute."
        )


def _render_quality(dataset_id: str) -> None:
    st.subheader("Data quality")
    st.caption(
        "Missing values, duplicates, and per-column gaps as the backend profiled "
        "them. Nothing on this panel is calculated in the browser."
    )

    refresh = st.button("Refresh quality", key=_REFRESH_KEY)
    report = _quality(dataset_id, refresh=refresh)
    if report is None:
        return

    rows, columns, missing, duplicates = st.columns(4)
    rows.metric("Rows", f"{report.row_count:,}")
    columns.metric("Columns", f"{report.column_count:,}")
    missing.metric(
        "Missing cells",
        f"{report.missing.missing_cells:,}",
        help=f"{report.missing.missing_percentage:.1f}% of all cells",
    )
    duplicates.metric(
        "Duplicate rows",
        f"{report.duplicates.duplicate_rows:,}",
        help=f"{report.duplicates.duplicate_percentage:.1f}% of all rows",
    )

    st.dataframe(
        [
            {
                "Column": column.name,
                "Type": column.data_type,
                "Missing": column.missing_count,
                "Missing %": round(column.missing_percentage, 2),
            }
            for column in report.columns
        ],
        hide_index=True,
    )

    _render_numeric_summaries(report.columns)
    _render_categorical_summaries(report.columns)
    _render_correlation(report)

    for warning in report.warnings:
        st.warning(warning.message)


# ---------------------------------------------------------------------------
# Plan builder
# ---------------------------------------------------------------------------


def _move_operation(index: int, offset: int) -> None:
    operations = _operations()
    target = index + offset
    if not 0 <= target < len(operations):
        return
    operations[index], operations[target] = operations[target], operations[index]
    st.session_state[state_module.PREPARE_PLAN] = operations
    st.rerun()


def _remove_operation(index: int) -> None:
    operations = _operations()
    if not 0 <= index < len(operations):
        return
    del operations[index]
    st.session_state[state_module.PREPARE_PLAN] = operations
    st.rerun()


def _render_plan(operations: list[dict[str, Any]]) -> None:
    if not operations:
        st.info("No operations yet. Add one below or propose a plan with AI.")
        return

    for index, operation in enumerate(operations):
        summary, edit, up, down, remove = st.columns([6, 1, 1, 1, 1])
        summary.markdown(f"**{index + 1}.** {prepare.operation_summary(operation)}")
        if edit.button("Edit", key=f"{state_module.STATE_PREFIX}edit.{index}"):
            # Widget state survives dataset switches and earlier edit sessions.
            # Clear it before opening a form so its defaults come from the
            # operation being edited, not from stale widgets.
            _clear_edit_widgets()
            st.session_state[state_module.PREPARE_EDIT_INDEX] = index
            st.rerun()
        if up.button("↑", key=f"{state_module.STATE_PREFIX}up.{index}", disabled=index == 0):
            _move_operation(index, -1)
        if down.button(
            "↓",
            key=f"{state_module.STATE_PREFIX}down.{index}",
            disabled=index == len(operations) - 1,
        ):
            _move_operation(index, 1)
        if remove.button("Remove", key=f"{state_module.STATE_PREFIX}remove.{index}"):
            _remove_operation(index)


def _render_value_input(
    kind: str,
    column: str,
    *,
    key: str | None = None,
    value: Any = None,
) -> Any:
    """The value widget that matches a column kind."""

    widget_key = key or f"{state_module.STATE_PREFIX}value.{column}"
    if kind == "numeric":
        number = (
            float(value)
            if isinstance(value, (int, float)) and not isinstance(value, bool)
            else 0.0
        )
        return st.number_input("Value", value=number, key=widget_key)
    if kind == "boolean":
        options = (True, False)
        selected = value if isinstance(value, bool) else True
        return st.selectbox(
            "Value",
            options,
            index=options.index(selected),
            format_func=lambda item: str(item),
            key=widget_key,
        )
    text = value if isinstance(value, str) else ""
    return st.text_input("Value", value=text, key=widget_key)


def _render_add_operation(schema: DatasetSchema, at_limit: bool) -> None:
    kinds = schema.kinds
    columns = [column.name for column in schema.columns]
    if not columns:
        st.info("This dataset reports no columns, so there is nothing to prepare.")
        return

    kind = st.selectbox(
        "Operation",
        prepare.OPERATION_KINDS,
        format_func=lambda value: prepare.OPERATION_LABELS.get(value, value),
        key=_ADD_KIND_KEY,
    )

    fields: dict[str, Any] = {}
    raw_values: str | None = None
    value_kind = ""

    if kind == "drop_duplicates":
        fields["columns"] = st.multiselect(
            "Columns to compare (leave empty for all)",
            columns,
            key=f"{state_module.STATE_PREFIX}add.dup",
        )
    elif kind == "drop_missing":
        fields["how"] = st.radio(
            "Drop a row when",
            ("any", "all"),
            horizontal=True,
            format_func=lambda value: (
                "any selected value is missing"
                if value == "any"
                else "all selected values are missing"
            ),
            key=f"{state_module.STATE_PREFIX}add.how",
        )
        fields["columns"] = st.multiselect(
            "Columns to inspect (leave empty for all)",
            columns,
            key=f"{state_module.STATE_PREFIX}add.missing",
        )
    elif kind == "fill_missing":
        fillable = [
            column for column in columns if prepare.supports_fill(kinds.get(column, ""))
        ]
        if not fillable:
            st.info("No column in this dataset can take a fill value.")
            return
        column = st.selectbox(
            "Column", fillable, key=f"{state_module.STATE_PREFIX}add.fill"
        )
        fields["column"] = column
        value_kind = kinds.get(column, "")
        fields["value"] = _render_value_input(value_kind, column)
    elif kind == "trim_text":
        text_columns = [
            column for column in columns if prepare.supports_trim(kinds.get(column, ""))
        ]
        if not text_columns:
            st.info("This dataset has no text columns to trim.")
            return
        fields["columns"] = st.multiselect(
            "Text columns", text_columns, key=f"{state_module.STATE_PREFIX}add.trim"
        )
    elif kind == "drop_columns":
        fields["columns"] = st.multiselect(
            "Columns to drop", columns, key=f"{state_module.STATE_PREFIX}add.drop"
        )
    elif kind == "rename_column":
        column = st.selectbox(
            "Column", columns, key=f"{state_module.STATE_PREFIX}add.rename"
        )
        fields["column"] = column
        fields["new_name"] = st.text_input(
            "New name", key=f"{state_module.STATE_PREFIX}add.new_name"
        )
    else:  # filter_rows
        column = st.selectbox(
            "Column", columns, key=f"{state_module.STATE_PREFIX}add.filter"
        )
        fields["column"] = column
        value_kind = kinds.get(column, "")
        operators = prepare.operators_for_kind(value_kind)
        operator = st.selectbox(
            "Comparison",
            operators,
            format_func=lambda value: prepare.OPERATOR_LABELS.get(value, value),
            key=f"{state_module.STATE_PREFIX}add.operator.{column}",
        )
        fields["operator"] = operator
        if operator in prepare.LIST_OPERATORS:
            raw_values = st.text_area(
                "Values, one per line",
                help=(
                    "Leading and trailing spaces are kept. Blank lines are "
                    'ignored; a line containing only "" means an empty string.'
                    if value_kind == "string"
                    else "One value per line."
                ),
                key=f"{state_module.STATE_PREFIX}add.values.{column}",
            )
        elif operator not in prepare.NULL_OPERATORS:
            fields["value"] = _render_value_input(value_kind, column)

    if at_limit:
        st.caption(
            f"This plan already holds {prepare.MAX_OPERATIONS} operations, the "
            "maximum the backend accepts."
        )

    if not st.button(
        "Add operation",
        type="primary",
        disabled=at_limit,
        key=_ADD_BUTTON_KEY,
    ):
        return

    try:
        if raw_values is not None:
            fields["values"] = prepare.parse_list_values(value_kind, raw_values)
        if value_kind == "numeric" and isinstance(fields.get("value"), float):
            fields["value"] = prepare.number_value(fields["value"])
        operation = prepare.build_operation(kind, **fields)
    except prepare.PlanError as error:
        st.error(str(error))
        return

    st.session_state[state_module.PREPARE_PLAN] = [*_operations(), operation]
    st.rerun()


def _format_list_values(values: list[Any]) -> str:
    """Render stored list filter values back into the one-per-line editor."""

    lines: list[str] = []
    for value in values:
        if isinstance(value, bool):
            lines.append("true" if value else "false")
        elif isinstance(value, str):
            lines.append(
                prepare.EMPTY_TEXT_LITERAL if value == "" else value
            )
        else:
            lines.append(str(value))
    return "\n".join(lines)


def _clear_edit_widgets() -> None:
    for key in list(st.session_state.keys()):
        if isinstance(key, str) and key.startswith(_EDIT_PREFIX):
            st.session_state.pop(key, None)


def _render_edit_operation(
    index: int,
    operation: dict[str, Any],
    schema: DatasetSchema,
) -> None:
    """Edit the parameters of one existing operation."""

    kind = operation.get("kind")
    if kind not in prepare.OPERATION_KINDS:
        st.error("This operation kind is not supported by the editor.")
        return

    prefix = f"{_EDIT_PREFIX}{index}."
    columns = [column.name for column in schema.columns]
    kinds = schema.kinds
    fields: dict[str, Any] = {}
    raw_values: str | None = None
    value_kind = ""

    st.markdown(f"**Edit operation {index + 1}: {prepare.OPERATION_LABELS.get(kind, kind)}**")

    if kind == "drop_duplicates":
        existing = operation.get("columns") or []
        fields["columns"] = st.multiselect(
            "Columns to compare (leave empty for all)",
            columns,
            default=[name for name in existing if name in columns],
            key=f"{prefix}dup",
        )
    elif kind == "drop_missing":
        how = operation.get("how")
        options = ("any", "all")
        fields["how"] = st.radio(
            "Drop a row when",
            options,
            index=options.index(how) if how in options else 0,
            horizontal=True,
            format_func=lambda value: (
                "any selected value is missing"
                if value == "any"
                else "all selected values are missing"
            ),
            key=f"{prefix}how",
        )
        existing = operation.get("columns") or []
        fields["columns"] = st.multiselect(
            "Columns to inspect (leave empty for all)",
            columns,
            default=[name for name in existing if name in columns],
            key=f"{prefix}missing",
        )
    elif kind == "fill_missing":
        fillable = [
            column
            for column in columns
            if prepare.supports_fill(kinds.get(column, ""))
        ]
        current = operation.get("column")
        options = fillable or columns
        column = st.selectbox(
            "Column",
            options,
            index=options.index(current) if current in options else 0,
            key=f"{prefix}fill",
        )
        fields["column"] = column
        value_kind = kinds.get(column, "")
        fields["value"] = _render_value_input(
            value_kind,
            column,
            key=f"{prefix}value.{column}",
            value=operation.get("value"),
        )
    elif kind == "trim_text":
        text_columns = [
            column
            for column in columns
            if prepare.supports_trim(kinds.get(column, ""))
        ]
        existing = operation.get("columns") or []
        fields["columns"] = st.multiselect(
            "Text columns",
            text_columns,
            default=[name for name in existing if name in text_columns],
            key=f"{prefix}trim",
        )
    elif kind == "drop_columns":
        existing = operation.get("columns") or []
        fields["columns"] = st.multiselect(
            "Columns to drop",
            columns,
            default=[name for name in existing if name in columns],
            key=f"{prefix}drop",
        )
    elif kind == "rename_column":
        current = operation.get("column")
        column = st.selectbox(
            "Column",
            columns,
            index=columns.index(current) if current in columns else 0,
            key=f"{prefix}rename",
        )
        fields["column"] = column
        fields["new_name"] = st.text_input(
            "New name",
            value=str(operation.get("new_name") or ""),
            key=f"{prefix}new_name",
        )
    else:  # filter_rows
        current = operation.get("column")
        column = st.selectbox(
            "Column",
            columns,
            index=columns.index(current) if current in columns else 0,
            key=f"{prefix}filter",
        )
        fields["column"] = column
        value_kind = kinds.get(column, "")
        operators = prepare.operators_for_kind(value_kind)
        operator = operation.get("operator")
        fields["operator"] = st.selectbox(
            "Comparison",
            operators,
            index=operators.index(operator) if operator in operators else 0,
            format_func=lambda value: prepare.OPERATOR_LABELS.get(value, value),
            key=f"{prefix}operator.{column}",
        )
        if fields["operator"] in prepare.LIST_OPERATORS:
            raw_values = st.text_area(
                "Values, one per line",
                value=_format_list_values(operation.get("values") or []),
                key=f"{prefix}values.{column}",
            )
        elif fields["operator"] not in prepare.NULL_OPERATORS:
            fields["value"] = _render_value_input(
                value_kind,
                column,
                key=f"{prefix}value.{column}",
                value=operation.get("value"),
            )

    save_col, cancel_col = st.columns(2)
    if save_col.button("Save changes", key=f"{prefix}save"):
        try:
            if raw_values is not None:
                fields["values"] = prepare.parse_list_values(value_kind, raw_values)
            if value_kind == "numeric" and isinstance(fields.get("value"), float):
                fields["value"] = prepare.number_value(fields["value"])
            updated = prepare.build_operation(kind, **fields)
        except prepare.PlanError as error:
            st.error(str(error))
            return
        operations = _operations()
        if not 0 <= index < len(operations):
            return
        operations[index] = updated
        st.session_state[state_module.PREPARE_PLAN] = operations
        st.session_state[state_module.PREPARE_EDIT_INDEX] = None
        _clear_edit_widgets()
        st.rerun()
    if cancel_col.button("Cancel edit", key=f"{prefix}cancel"):
        st.session_state[state_module.PREPARE_EDIT_INDEX] = None
        _clear_edit_widgets()
        st.rerun()


def _stored_ai_proposal(dataset_id: str) -> dict[str, Any] | None:
    stored = st.session_state.get(state_module.PREPARE_AI_PROPOSAL)
    if not isinstance(stored, dict) or stored.get("dataset_id") != dataset_id:
        return None
    plan = stored.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("operations"), list):
        return None
    return stored


def _adopt_ai_proposal(operations: list[dict[str, Any]], *, replace: bool) -> None:
    current: list[dict[str, Any]] = [] if replace else _operations()
    combined = [*current, *(dict(operation) for operation in operations)]
    if len(combined) > prepare.MAX_OPERATIONS:
        st.error(
            f"The combined plan would exceed the {prepare.MAX_OPERATIONS} "
            "operations the backend accepts."
        )
        return
    st.session_state[state_module.PREPARE_PLAN] = combined
    st.session_state[state_module.PREPARE_PREVIEW] = None
    st.session_state[state_module.PREPARE_ATTEMPT] = None
    st.session_state[state_module.PREPARE_STATUS] = "idle"
    st.session_state[state_module.PREPARE_ERROR] = None
    st.session_state[state_module.PREPARE_EDIT_INDEX] = None
    st.session_state[state_module.PREPARE_AI_PROPOSAL] = None
    _clear_edit_widgets()
    st.rerun()


def _render_ai_planner(dataset_id: str) -> None:
    """Propose strict preparation plans without ever previewing or applying."""

    st.subheader("AI preparation planner")
    st.caption(
        "Describe a cleaning goal and the backend will propose a strict plan "
        "for review. Nothing is previewed, applied, or saved until you choose "
        "to use the proposal and confirm the usual steps below."
    )

    question = st.text_area(
        "Describe the preparation",
        key=_AI_QUESTION_KEY,
        max_chars=5000,
        placeholder="Remove duplicate rows and fill missing discounts with 0",
    )
    current_operations = _operations()
    propose_col, refine_col = st.columns(2)
    propose = propose_col.button(
        "Propose plan with AI",
        key=_AI_PROPOSE_KEY,
        disabled=not question.strip(),
    )
    refine = refine_col.button(
        "Refine current plan",
        key=_AI_REFINE_KEY,
        disabled=not question.strip() or not current_operations,
    )

    if propose or refine:
        current_plan: dict[str, Any] | None = None
        if refine:
            try:
                current_plan = _current_plan()
            except prepare.PlanError as error:
                st.error(str(error))
                return
        try:
            with st.spinner("Asking for a preparation plan..."):
                with ApiClient() as client:
                    proposal = client.plan_preparation(
                        dataset_id,
                        question.strip(),
                        current_plan=current_plan,
                    )
        except FrontendError as error:
            st.session_state[state_module.PREPARE_AI_ERROR] = describe_api_error(error)
            st.session_state[state_module.PREPARE_AI_PROPOSAL] = None
        else:
            if isinstance(proposal, PreparationProposal) and proposal.status == "planned" and proposal.plan:
                st.session_state[state_module.PREPARE_AI_PROPOSAL] = {
                    "dataset_id": dataset_id,
                    "plan": proposal.plan,
                    "question": question.strip(),
                    "refined": refine,
                }
                st.session_state[state_module.PREPARE_AI_ERROR] = None
            else:
                reason = proposal.reason_code or "unsupported_operation"
                st.session_state[state_module.PREPARE_AI_ERROR] = (
                    _AI_REASON_MESSAGES.get(
                        reason,
                        "The AI could not propose a valid preparation plan.",
                    )
                )
                st.session_state[state_module.PREPARE_AI_PROPOSAL] = None
        st.rerun()

    message = st.session_state.get(state_module.PREPARE_AI_ERROR)
    if isinstance(message, str) and message:
        st.warning(message)

    stored = _stored_ai_proposal(dataset_id)
    if stored is None:
        return

    st.markdown("**Proposed operations**")
    st.caption(f"Request: {stored.get('question')}")
    operations = [
        operation
        for operation in stored["plan"]["operations"]
        if isinstance(operation, dict)
    ]
    if not operations:
        st.info("The AI returned no operations.")
        return
    for index, operation in enumerate(operations, start=1):
        st.markdown(f"{index}. {prepare.operation_summary(operation)}")

    use_col, append_col, dismiss_col = st.columns(3)
    if use_col.button("Use proposal in plan", key=_AI_USE_KEY):
        _adopt_ai_proposal(operations, replace=True)
    if append_col.button(
        "Append proposal to plan",
        key=_AI_APPEND_KEY,
        disabled=len(current_operations) + len(operations) > prepare.MAX_OPERATIONS,
    ):
        _adopt_ai_proposal(operations, replace=False)
    if dismiss_col.button("Dismiss proposal", key=_AI_DISMISS_KEY):
        st.session_state[state_module.PREPARE_AI_PROPOSAL] = None
        st.rerun()
    st.caption(
        "Using a proposal only edits the plan shown below. Apply still requires "
        "a preview and explicit confirmation."
    )


def _render_plan_builder(schema: DatasetSchema) -> None:
    st.subheader("Preparation plan")
    st.caption(
        "Operations run in order, top to bottom. The backend validates the whole "
        "plan against the dataset before anything is shown."
    )
    operations = _operations()
    _render_plan(operations)
    st.caption(f"{len(operations)} of {prepare.MAX_OPERATIONS} operations")
    edit_index = st.session_state.get(state_module.PREPARE_EDIT_INDEX)
    if (
        isinstance(edit_index, int)
        and not isinstance(edit_index, bool)
        and 0 <= edit_index < len(operations)
    ):
        st.divider()
        _render_edit_operation(edit_index, operations[edit_index], schema)
    st.divider()
    _render_add_operation(schema, at_limit=len(operations) >= prepare.MAX_OPERATIONS)


# ---------------------------------------------------------------------------
# Preview
# ---------------------------------------------------------------------------


def _render_effects(preview: PreparationPreview) -> None:
    if not preview.effects:
        return
    st.dataframe(
        [
            {
                "Operation": effect.kind,
                "Rows before": effect.rows_before,
                "Rows after": effect.rows_after,
                "Columns before": len(effect.columns_before),
                "Columns after": len(effect.columns_after),
            }
            for effect in preview.effects
        ],
        hide_index=True,
    )


def _render_preview_body(preview: PreparationPreview) -> None:
    source, result = st.columns(2)
    source.metric(
        "Rows before",
        f"{preview.source.row_count:,}",
        help=f"{preview.source.column_count:,} columns",
    )
    result.metric(
        "Rows after",
        f"{preview.result.row_count:,}",
        help=f"{preview.result.column_count:,} columns",
    )

    st.markdown("**Resulting columns**")
    st.dataframe(
        [
            {"Column": column.name, "Kind": column.kind}
            for column in preview.columns
        ],
        hide_index=True,
    )

    _render_effects(preview)

    if preview.rows:
        table = [
            {column.name: row.get(column.name) for column in preview.columns}
            for row in preview.rows
        ]
        st.dataframe(table, hide_index=True)
    else:
        st.info("The result has no rows to show.")

    for warning in preview.warnings:
        st.warning(warning.message)

    if preview.truncated:
        st.caption(
            f"Showing the first {preview.returned_rows:,} of "
            f"{preview.result.row_count:,} rows."
        )
    else:
        st.caption(f"Showing all {preview.returned_rows:,} rows.")


def _render_preview(dataset_id: str) -> None:
    st.subheader("Preview")
    st.caption(
        "Preview runs the plan on a copy and shows the result. It does not save "
        "anything and does not change the source dataset."
    )

    operations = _operations()
    limit = st.selectbox(
        "Rows to show",
        PREVIEW_LIMIT_OPTIONS,
        key=state_module.PREPARE_LIMIT,
    )

    if st.button(
        "Preview plan",
        type="primary",
        disabled=not operations,
        key=_PREVIEW_BUTTON_KEY,
    ):
        try:
            plan = _current_plan()
        except prepare.PlanError as error:
            st.error(str(error))
        else:
            try:
                with ApiClient() as client:
                    preview = client.preview_preparation(
                        dataset_id, plan, limit=limit
                    )
            except FrontendError as error:
                st.error(describe_api_error(error))
            else:
                st.session_state[state_module.PREPARE_PREVIEW] = {
                    "dataset_id": dataset_id,
                    "plan": plan,
                    "preview": preview,
                }

    stored = _stored_preview(dataset_id)
    if stored is None:
        if operations:
            st.info("Run a preview to see what this plan would produce.")
        return

    preview, previewed_plan = stored
    try:
        current = _current_plan()
    except prepare.PlanError:
        current = None

    if current != previewed_plan:
        st.warning(
            "The plan changed since this preview, so these results no longer "
            "describe it. Preview again before applying."
        )
        with st.expander("Show the earlier preview"):
            _render_preview_body(preview)
        return

    _render_preview_body(preview)


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------


_RETRY_KEY = f"{state_module.STATE_PREFIX}prepare_retry_button"
_RESTART_KEY = f"{state_module.STATE_PREFIX}prepare_restart_button"
_START_NEW_KEY = f"{state_module.STATE_PREFIX}prepare_new_attempt_button"
_START_PREPARATION_KEY = f"{state_module.STATE_PREFIX}prepare_new_preparation_button"


def _attempt_for(dataset_id: str) -> prepare.Attempt | None:
    """The stored attempt, but only when it belongs to this dataset."""

    attempt = st.session_state.get(state_module.PREPARE_ATTEMPT)
    if isinstance(attempt, prepare.Attempt) and attempt.dataset_id == dataset_id:
        return attempt
    return None


def _start_new_attempt() -> None:
    """Abandon the current attempt. The last applied version stays visible."""

    st.session_state[state_module.PREPARE_ATTEMPT] = None
    st.session_state[state_module.PREPARE_STATUS] = "idle"
    st.session_state[state_module.PREPARE_ERROR] = None
    st.rerun()


def _render_stored_error() -> None:
    """Show the safe message for the apply that put this attempt in its state."""

    message = st.session_state.get(state_module.PREPARE_ERROR)
    if isinstance(message, str) and message:
        st.error(message)


def _render_last_result() -> None:
    """Show the last successful apply, independently of the current plan."""

    result = st.session_state.get(state_module.PREPARE_RESULT)
    if isinstance(result, PreparationApplyResult):
        st.divider()
        st.subheader("Last applied version")
        _render_result(result)


def _render_uncertain(dataset_id: str) -> None:
    st.warning(
        "The apply result is unknown — the request timed out or the connection "
        "dropped. Retry this apply: it reuses the same operation identifier, so "
        "it cannot create a second version. Resolve it before applying a "
        "different plan."
    )
    if st.button("Retry this apply", type="primary", key=_RETRY_KEY):
        _retry_uncertain(dataset_id)
    if st.button("Start a new attempt anyway", key=_RESTART_KEY):
        _start_new_attempt()


def _render_result(result: PreparationApplyResult) -> None:
    if result.created:
        st.success("A new dataset version was created.")
    else:
        st.success(
            "This apply had already been completed, so the existing version was "
            "returned instead of creating another one."
        )

    st.code(result.dataset_id, language=None)
    st.caption(f"Parent dataset: {result.parent_dataset_id}")
    st.caption(f"Plan hash: {result.plan_hash}")

    rows, columns = st.columns(2)
    rows.metric("Rows", f"{result.result.row_count:,}")
    columns.metric("Columns", f"{result.result.column_count:,}")

    if result.effects:
        st.dataframe(
            [
                {
                    "Operation": effect.kind,
                    "Rows before": effect.rows_before,
                    "Rows after": effect.rows_after,
                }
                for effect in result.effects
            ],
            hide_index=True,
        )

    st.caption(
        "The source dataset was not modified: this is a separate version with its "
        "own identifier."
    )

    if st.button("Open this version", key=f"{state_module.STATE_PREFIX}open_version"):
        _open_version(result.dataset_id)


def _propagate_sample_lineage(parent_id: str, derived_id: str) -> None:
    """Carry verified sample identity from a parent to its derived version."""

    sample_id = state_module.sample_id_for_lineage(parent_id)
    if sample_id is not None:
        state_module.set_sample_lineage(derived_id, sample_id)


def _run_apply(dataset_id: str, operation_id: str, plan: dict[str, Any]) -> None:
    """Send one Apply with an explicit operation identifier."""

    st.session_state[state_module.PREPARE_STATUS] = _STATUS_APPLYING
    try:
        with ApiClient() as client:
            result = client.apply_preparation(dataset_id, operation_id, plan)
    except FrontendError as error:
        if error.kind in (ErrorKind.TIMEOUT, ErrorKind.UNAVAILABLE):
            st.session_state[state_module.PREPARE_STATUS] = _STATUS_UNCERTAIN
        elif error.status_code == 409:
            st.session_state[state_module.PREPARE_STATUS] = _STATUS_CONFLICT
        else:
            st.session_state[state_module.PREPARE_STATUS] = _STATUS_FAILED
        st.session_state[state_module.PREPARE_ERROR] = describe_api_error(error)
        return

    _propagate_sample_lineage(result.parent_dataset_id, result.dataset_id)
    st.session_state[state_module.PREPARE_STATUS] = _STATUS_APPLIED
    st.session_state[state_module.PREPARE_ERROR] = None
    st.session_state[state_module.PREPARE_RESULT] = result


def _apply_current(dataset_id: str) -> None:
    """Apply the plan as it stands, reusing an attempt only for this request."""

    try:
        plan = _current_plan()
    except prepare.PlanError as error:
        st.error(str(error))
        return

    attempt, _created = prepare.ensure_attempt(
        _attempt_for(dataset_id), dataset_id, plan
    )
    st.session_state[state_module.PREPARE_ATTEMPT] = attempt
    _run_apply(dataset_id, attempt.operation_id, plan)
    st.rerun()


def _retry_uncertain(dataset_id: str) -> None:
    """Retry the stored attempt, never the current plan.

    A timeout leaves the outcome unknown, so the retry must reproduce exactly
    the request whose result is missing — including its plan — under the same
    operation identifier.
    """

    attempt = _attempt_for(dataset_id)
    if attempt is None:
        st.session_state[state_module.PREPARE_STATUS] = "idle"
        st.rerun()
        return
    _run_apply(dataset_id, attempt.operation_id, attempt.plan)
    st.rerun()


def _render_apply(dataset_id: str) -> None:
    st.subheader("Apply")
    st.caption(
        "Applying stores the previewed result as a new dataset version. The "
        "original dataset is never overwritten or deleted."
    )

    status = st.session_state.get(state_module.PREPARE_STATUS, "idle")
    attempt = _attempt_for(dataset_id)
    try:
        current = _current_plan()
    except prepare.PlanError:
        current = None

    if status == _STATUS_UNCERTAIN:
        _render_stored_error()
        _render_uncertain(dataset_id)
        _render_last_result()
        return

    if status == _STATUS_CONFLICT and (
        attempt is None or current == attempt.plan
    ):
        _render_stored_error()
        st.error(
            "This attempt conflicts with an earlier apply. Start a new attempt "
            "to continue."
        )
        if st.button("Start a new attempt", key=_START_NEW_KEY):
            _start_new_attempt()
        _render_last_result()
        return

    if (
        status == _STATUS_APPLIED
        and attempt is not None
        and current == attempt.plan
    ):
        # The same plan is already applied. Offering Apply here would only
        # replay the same operation, so completion is explicit instead.
        st.info(
            "This plan has been applied. Start a new preparation to build "
            "another version from this dataset."
        )
        if st.button("Start a new preparation", key=_START_PREPARATION_KEY):
            _start_new_attempt()
        _render_last_result()
        return

    if status == _STATUS_APPLYING:
        st.info("Applying the plan...")
        _render_last_result()
        return

    if status == _STATUS_FAILED:
        _render_stored_error()
        st.info(
            "Retrying this plan keeps the same operation identifier; a changed "
            "plan starts a new attempt."
        )
    elif status == _STATUS_APPLIED:
        st.info(
            "A previous plan was applied; its version is below. This plan has "
            "not been applied."
        )
    elif status == _STATUS_CONFLICT:
        st.info(
            "The previous attempt conflicted. This changed plan starts a new "
            "attempt when applied."
        )

    stored = _stored_preview(dataset_id)
    if stored is None:
        st.info("Preview the plan before applying it.")
        _render_last_result()
        return

    _preview, previewed_plan = stored
    if current != previewed_plan:
        # A preview authorises only the exact plan it was run for.
        st.info("The plan has changed since the last preview. Preview it again.")
        _render_last_result()
        return

    confirmed = st.checkbox(
        "I understand this creates a new dataset version.",
        key=_CONFIRM_KEY,
    )

    if st.button(
        "Apply plan",
        type="primary",
        disabled=not confirmed,
        key=_APPLY_BUTTON_KEY,
    ):
        _apply_current(dataset_id)

    if status == _STATUS_FAILED and st.button(
        "Start a new attempt", key=_START_NEW_KEY
    ):
        _start_new_attempt()

    _render_last_result()


# ---------------------------------------------------------------------------
# Version history
# ---------------------------------------------------------------------------

_VERSIONS_REFRESH_KEY = f"{state_module.STATE_PREFIX}prepare_versions_refresh"
_OPEN_SELECTED_KEY = f"{state_module.STATE_PREFIX}prepare_open_selected"
_OPEN_SOURCE_KEY = f"{state_module.STATE_PREFIX}prepare_open_source"


def _display_timestamp(value: str) -> str:
    """Render an ISO timestamp in UTC, falling back to the raw value."""

    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return value
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


def _version_label(version: DatasetVersion) -> str:
    kind = "Original" if version.is_source else "Derived"
    return (
        f"{kind} · {_display_timestamp(version.created_at)} · "
        f"{version.dataset_id[:8]}"
    )


def _versions(dataset_id: str) -> DatasetVersions | None:
    """Return the active dataset's version chain, fetching it at most once."""

    cached = st.session_state.get(state_module.PREPARE_VERSIONS)
    if (
        isinstance(cached, dict)
        and cached.get("dataset_id") == dataset_id
        and isinstance(cached.get("versions"), DatasetVersions)
    ):
        return cached["versions"]

    try:
        with st.spinner("Loading version history..."):
            with ApiClient() as client:
                versions = client.get_versions(dataset_id)
    except FrontendError as error:
        st.error(describe_api_error(error))
        st.caption(
            "The version history could not be loaded. The active dataset is "
            "unchanged; refresh the page or try again."
        )
        return None

    st.session_state[state_module.PREPARE_VERSIONS] = {
        "dataset_id": dataset_id,
        "versions": versions,
    }
    return versions


def _open_version(target_id: str) -> None:
    """Activate one version after loading *its own* metadata.

    The active dataset is only replaced after the metadata request succeeds, so
    a failure leaves the current selection untouched. Verified sample lineage,
    never a filename, decides whether guidance is re-resolved; only plans the
    backend validates against that version remain visible.
    """

    # Verified lineage, not the active tag or filename, decides whether this
    # dataset belongs to a curated sample family.
    sample_id = state_module.sample_id_for_lineage(target_id)
    try:
        with st.spinner("Opening the selected version..."):
            with ApiClient() as client:
                metadata = client.get_dataset_metadata(target_id)
                guidance = (
                    sample_guidance_module.resolve(client, target_id, sample_id)
                    if sample_id is not None
                    else None
                )
    except FrontendError as error:
        st.error(describe_api_error(error))
        st.caption("The active dataset was not changed.")
        return

    state_module.set_active_dataset(metadata.dataset_id, metadata)
    _reset_preparation()
    if guidance is not None:
        state_module.set_sample_guidance(guidance.as_dict())
        if guidance.sample_id is not None:
            state_module.set_active_sample(guidance.sample_id, metadata.dataset_id)
    st.rerun()


def _render_versions(dataset_id: str, metadata: DatasetMetadata) -> None:
    st.subheader("Version history")
    st.caption(
        "Every applied plan creates a new immutable version. Opening a version "
        "only changes which dataset this session works on; it never modifies or "
        "deletes data."
    )

    if st.button("Refresh version history", key=_VERSIONS_REFRESH_KEY):
        st.session_state[state_module.PREPARE_VERSIONS] = None
        st.rerun()

    versions = _versions(dataset_id)
    if versions is None:
        return
    if not versions.versions:
        st.info("The backend returned no versions for this dataset.")
        return

    st.dataframe(
        [
            {
                "Version": "Original dataset" if version.is_source else "Derived",
                "Dataset": version.dataset_id[:8],
                "Created": _display_timestamp(version.created_at),
                "Plan": (
                    f"{version.plan_hash[:12]}…" if version.plan_hash else "—"
                ),
                "Operation": (
                    f"{version.operation_id[:8]}…"
                    if version.operation_id
                    else "—"
                ),
                "Status": "Active" if version.dataset_id == dataset_id else "—",
            }
            for version in versions.versions
        ],
        hide_index=True,
    )

    if not versions.complete:
        st.warning(
            "This history is incomplete: at least one earlier version is no "
            "longer available, so the chain starts at the oldest version that "
            "still exists."
        )

    st.caption(f"Active version: {dataset_id}")
    st.caption(
        f"Active file: {metadata.filename} · {metadata.row_count:,} rows · "
        f"{metadata.column_count:,} columns · {metadata.file_type.upper()}"
    )

    ids = [version.dataset_id for version in versions.versions]
    labels = {
        version.dataset_id: _version_label(version)
        for version in versions.versions
    }
    stored = st.session_state.get(state_module.PREPARE_VERSION_CHOICE)
    if stored not in ids:
        # Safe here: the selector has not been created in this run yet.
        st.session_state.pop(state_module.PREPARE_VERSION_CHOICE, None)
    index = ids.index(dataset_id) if dataset_id in ids else 0
    selected = st.selectbox(
        "Version",
        ids,
        index=index,
        format_func=lambda value: labels[value],
        key=state_module.PREPARE_VERSION_CHOICE,
    )
    if st.button(
        "Open selected version",
        disabled=selected == dataset_id,
        key=_OPEN_SELECTED_KEY,
    ):
        _open_version(selected)

    active_is_source = any(
        version.dataset_id == dataset_id and version.is_source
        for version in versions.versions
    )
    if active_is_source:
        return

    source = versions.source
    if source is None:
        st.caption(
            "The original dataset is not part of this history, so there is no "
            "return action. Only versions the backend still reports can be "
            "opened."
        )
        return

    if st.button("Open the original dataset", key=_OPEN_SOURCE_KEY):
        _open_version(source.dataset_id)


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def render() -> None:
    """Render the Data Preparation workspace."""

    st.title("Prepare")
    st.caption(
        "Inspect data quality, build a preparation plan, preview it, and store "
        "the result as a new dataset version."
    )

    metadata = st.session_state.get(state_module.DATASET_METADATA)
    dataset_id = st.session_state.get(state_module.DATASET_ID)
    if not isinstance(metadata, DatasetMetadata) or not isinstance(dataset_id, str):
        st.info(
            "No dataset is active. Upload a CSV or Excel file on the Dataset page "
            "to prepare it here."
        )
        return

    st.markdown(f"**Active dataset:** {metadata.filename}")
    st.caption(
        f"{metadata.row_count:,} rows · {metadata.column_count:,} columns · "
        f"dataset {dataset_id}"
    )

    st.divider()
    _render_quality(dataset_id)

    st.divider()
    schema = _schema(dataset_id)
    if schema is None:
        st.info("The plan builder needs the dataset schema, which is unavailable.")
        return
    _render_ai_planner(dataset_id)
    st.divider()
    _render_plan_builder(schema)

    st.divider()
    _render_preview(dataset_id)

    st.divider()
    _render_apply(dataset_id)

    st.divider()
    _render_versions(dataset_id, metadata)
    st.divider()
    navigation.page_link(
        "analyst", label="Analyse the active version in the Analyst", icon="💬"
    )
    navigation.page_link(
        "explorer", label="Inspect the active version in the Explorer", icon="🔍"
    )
