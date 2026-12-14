"""Preparation plan construction and Apply-attempt bookkeeping.

Pure functions only: no Streamlit, no Pandas, no HTTP. The backend owns every
data decision, so this module does not decide whether a column exists or whether
a comparison makes sense for it. It assembles the discriminated-union payload
the backend accepts and refuses to build one that is structurally invalid, so
the UI cannot send a plan the schema would reject before it is even read.

The operation vocabulary below mirrors
``datapilot.preparation.plan``. A test asserts the two agree, because the
frontend may not import the backend implementation at runtime.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

#: The only operation kinds the backend defines.
OPERATION_KINDS: tuple[str, ...] = (
    "drop_duplicates",
    "drop_missing",
    "fill_missing",
    "trim_text",
    "drop_columns",
    "rename_column",
    "filter_rows",
)

#: The only filter operators the backend defines.
FILTER_OPERATORS: tuple[str, ...] = (
    "eq",
    "ne",
    "gt",
    "gte",
    "lt",
    "lte",
    "in",
    "not_in",
    "is_null",
    "not_null",
)

NULL_OPERATORS = frozenset({"is_null", "not_null"})
LIST_OPERATORS = frozenset({"in", "not_in"})
ORDERED_OPERATORS = frozenset({"gt", "gte", "lt", "lte"})

#: Bounds mirrored from the backend schema so the UI cannot build a plan that
#: is rejected for its size alone.
PLAN_VERSION = 1
MAX_OPERATIONS = 20
MAX_COLUMNS_PER_OPERATION = 50
MAX_FILTER_VALUES = 50
MAX_TEXT_VALUE_CHARS = 1_000
MAX_COLUMN_NAME_CHARS = 128

OPERATION_LABELS: dict[str, str] = {
    "drop_duplicates": "Drop duplicate rows",
    "drop_missing": "Drop rows with missing values",
    "fill_missing": "Fill missing values",
    "trim_text": "Trim text whitespace",
    "drop_columns": "Drop columns",
    "rename_column": "Rename a column",
    "filter_rows": "Keep rows matching a condition",
}

OPERATOR_LABELS: dict[str, str] = {
    "eq": "equals",
    "ne": "does not equal",
    "gt": "is greater than",
    "gte": "is at least",
    "lt": "is less than",
    "lte": "is at most",
    "in": "is one of",
    "not_in": "is not one of",
    "is_null": "is missing",
    "not_null": "is present",
}

#: Column kinds the backend's ``/schema`` endpoint reports.
COLUMN_KINDS = frozenset({"numeric", "datetime", "boolean", "string"})


class PlanError(ValueError):
    """A plan cannot be built from the current selections.

    The message is written for a user and is safe to display: it names the
    field that needs attention and never includes a value the backend sent.
    """


def _column_name(value: object, field: str) -> str:
    """Require one column reference the backend schema will accept."""

    if not isinstance(value, str) or not value:
        raise PlanError(f"{field} is required.")
    if len(value) > MAX_COLUMN_NAME_CHARS:
        raise PlanError(
            f"{field} must be at most {MAX_COLUMN_NAME_CHARS} characters."
        )
    if any(ord(character) < 0x20 or ord(character) == 0x7F for character in value):
        raise PlanError(f"{field} must not contain control characters.")
    return value


def _column_list(
    values: object,
    field: str,
    *,
    required: bool,
) -> list[str] | None:
    """Normalise a column selection, or ``None`` when "all columns" is meant."""

    if values is None:
        if required:
            raise PlanError(f"Select at least one {field}.")
        return None
    if isinstance(values, (str, bytes)):
        raise PlanError(f"Select {field} as a list.")
    items = list(values) if isinstance(values, Iterable) else []
    if not items:
        if required:
            raise PlanError(f"Select at least one {field}.")
        return None
    if len(items) > MAX_COLUMNS_PER_OPERATION:
        raise PlanError(
            f"An operation can use at most {MAX_COLUMNS_PER_OPERATION} columns."
        )
    names = [_column_name(item, field) for item in items]
    if len(set(names)) != len(names):
        raise PlanError("Each column can appear only once in an operation.")
    return names


def _scalar(value: object, field: str) -> bool | int | float | str:
    """Require one value the backend's ``ScalarValue`` union accepts."""

    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not math.isfinite(value):
            raise PlanError(f"{field} must be a finite number.")
        return value
    if isinstance(value, str):
        if len(value) > MAX_TEXT_VALUE_CHARS:
            raise PlanError(
                f"{field} must be at most {MAX_TEXT_VALUE_CHARS} characters."
            )
        return value
    raise PlanError(f"{field} must be a number, text, or true/false.")


def number_value(raw: float) -> int | float:
    """Send whole numbers as integers so integer columns can accept a fill."""

    return int(raw) if float(raw).is_integer() else float(raw)


#: How a text list expresses an intentional empty string. A blank line is a
#: separator (skipped), so it cannot mean "the empty value"; this literal can.
EMPTY_TEXT_LITERAL = '""'


def parse_list_values(kind: str, raw: str) -> list[bool | int | float | str]:
    """Turn one-value-per-line text into the typed list the backend expects.

    Text values are kept exactly as typed, including leading and trailing
    spaces: a filter must be able to match ``" north"`` and ``"north "``
    distinctly. Blank lines are skipped, and the literal ``""`` denotes an
    intentional empty string, because a blank line cannot be told apart from
    formatting. Numeric and boolean values are trimmed and parsed, where
    surrounding whitespace has no meaning.
    """

    if not isinstance(raw, str):
        raise PlanError("Enter at least one value, one per line.")

    if kind == "string":
        values: list[bool | int | float | str] = []
        for line in raw.splitlines():
            if line == "":
                continue
            values.append("" if line == EMPTY_TEXT_LITERAL else line)
        if not values:
            raise PlanError("Enter at least one value, one per line.")
        return values

    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    if not lines:
        raise PlanError("Enter at least one value, one per line.")

    parsed: list[bool | int | float | str] = []
    for line in lines:
        if kind == "numeric":
            try:
                parsed.append(number_value(float(line)))
            except ValueError:
                raise PlanError(f"'{line}' is not a number.") from None
        elif kind == "boolean":
            lowered = line.lower()
            if lowered in ("true", "yes", "1"):
                parsed.append(True)
            elif lowered in ("false", "no", "0"):
                parsed.append(False)
            else:
                raise PlanError(f"'{line}' is not true or false.")
        else:
            parsed.append(line)
    return parsed


def build_operation(kind: str, /, **fields: Any) -> dict[str, Any]:
    """Build one operation payload from user selections.

    Only fields that belong to the chosen kind are emitted, so the payload
    always matches the discriminated union exactly.
    """

    if kind not in OPERATION_KINDS:
        raise PlanError("That operation is not supported.")

    if kind == "drop_duplicates":
        columns = _column_list(fields.get("columns"), "columns", required=False)
        return {"kind": kind, "columns": columns}

    if kind == "drop_missing":
        how = fields.get("how")
        if how not in ("any", "all"):
            raise PlanError("Choose whether any or all values must be missing.")
        columns = _column_list(fields.get("columns"), "columns", required=False)
        return {"kind": kind, "how": how, "columns": columns}

    if kind == "fill_missing":
        column = _column_name(fields.get("column"), "Column")
        value = _scalar(fields.get("value"), "Fill value")
        return {"kind": kind, "column": column, "value": value}

    if kind == "trim_text":
        columns = _column_list(fields.get("columns"), "columns", required=True)
        return {"kind": kind, "columns": columns or []}

    if kind == "drop_columns":
        columns = _column_list(fields.get("columns"), "columns", required=True)
        return {"kind": kind, "columns": columns or []}

    if kind == "rename_column":
        column = _column_name(fields.get("column"), "Column")
        new_name = _column_name(fields.get("new_name"), "New name")
        if new_name == column:
            raise PlanError("The new name must differ from the current name.")
        return {"kind": kind, "column": column, "new_name": new_name}

    operator = fields.get("operator")
    if operator not in FILTER_OPERATORS:
        raise PlanError("Choose a supported comparison.")
    column = _column_name(fields.get("column"), "Column")
    payload: dict[str, Any] = {"kind": kind, "column": column, "operator": operator}

    if operator in NULL_OPERATORS:
        if fields.get("value") is not None or fields.get("values") is not None:
            raise PlanError("This comparison takes no value.")
        return payload

    if operator in LIST_OPERATORS:
        raw = fields.get("values")
        if isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
            raise PlanError("Enter at least one value.")
        candidates = list(raw)
        if not candidates:
            raise PlanError("Enter at least one value.")
        if len(candidates) > MAX_FILTER_VALUES:
            raise PlanError(f"At most {MAX_FILTER_VALUES} values are allowed.")
        payload["values"] = [_scalar(item, "Each value") for item in candidates]
        return payload

    if fields.get("value") is None:
        raise PlanError("Enter a value to compare against.")
    if fields.get("values") is not None:
        raise PlanError("This comparison takes a single value.")
    payload["value"] = _scalar(fields.get("value"), "Value")
    return payload


def build_plan(operations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Assemble the request payload, re-validating every stored operation."""

    if not operations:
        raise PlanError("Add at least one operation to the plan.")
    if len(operations) > MAX_OPERATIONS:
        raise PlanError(f"A plan can hold at most {MAX_OPERATIONS} operations.")

    built: list[dict[str, Any]] = []
    for entry in operations:
        if not isinstance(entry, Mapping) or "kind" not in entry:
            raise PlanError("The plan contains an operation it cannot read.")
        fields = {key: value for key, value in entry.items() if key != "kind"}
        built.append(build_operation(str(entry["kind"]), **fields))
    return {"version": PLAN_VERSION, "operations": built}


def operators_for_kind(kind: str) -> tuple[str, ...]:
    """The comparisons the backend defines for a column kind.

    Datetime columns accept only the null checks, and the ordering comparisons
    are defined for numeric columns alone. Offering the others would build plans
    the backend is certain to reject.
    """

    if kind == "datetime":
        return ("is_null", "not_null")
    if kind == "numeric":
        return FILTER_OPERATORS
    if kind in ("boolean", "string"):
        return ("eq", "ne", "in", "not_in", "is_null", "not_null")
    return ("is_null", "not_null")


def supports_fill(kind: str) -> bool:
    """Whether a column kind can take a scalar fill."""

    return kind != "datetime"


def supports_trim(kind: str) -> bool:
    """Whether a column kind holds plain text that can be trimmed."""

    return kind == "string"


def _preview_list(names: Sequence[str]) -> str:
    """Render a short, bounded column list for a summary line."""

    shown = ", ".join(names[:3])
    if len(names) > 3:
        return f"{shown} and {len(names) - 3} more"
    return shown


def operation_summary(operation: Mapping[str, Any]) -> str:
    """Describe one operation in a single readable line."""

    kind = operation.get("kind")
    if kind == "drop_duplicates":
        columns = operation.get("columns")
        if not columns:
            return "Drop duplicate rows across all columns"
        return f"Drop duplicate rows using {_preview_list(list(columns))}"
    if kind == "drop_missing":
        how = operation.get("how")
        columns = operation.get("columns")
        scope = "all columns" if not columns else _preview_list(list(columns))
        return f"Drop rows where {'any' if how == 'any' else 'all'} of {scope} is missing"
    if kind == "fill_missing":
        return (
            f"Fill missing values in '{operation.get('column')}' "
            f"with {operation.get('value')!r}"
        )
    if kind == "trim_text":
        columns = list(operation.get("columns") or [])
        return f"Trim whitespace in {_preview_list(columns)}"
    if kind == "drop_columns":
        columns = list(operation.get("columns") or [])
        return f"Drop {_preview_list(columns)}"
    if kind == "rename_column":
        return (
            f"Rename '{operation.get('column')}' "
            f"to '{operation.get('new_name')}'"
        )
    if kind == "filter_rows":
        column = operation.get("column")
        operator = str(operation.get("operator"))
        label = OPERATOR_LABELS.get(operator, operator)
        if operator in NULL_OPERATORS:
            return f"Keep rows where '{column}' {label}"
        if operator in LIST_OPERATORS:
            values = list(operation.get("values") or [])
            return f"Keep rows where '{column}' {label} {values}"
        return f"Keep rows where '{column}' {label} {operation.get('value')!r}"
    return "Unsupported operation"


# ---------------------------------------------------------------------------
# Apply attempts
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Attempt:
    """One logical Apply: a source dataset, the exact plan, and its identifier.

    The identifier is what makes a retry idempotent. It is reused only while the
    source and the plan payload are unchanged, and never regenerated because a
    request failed, timed out, or the page reran.
    """

    dataset_id: str
    plan: dict[str, Any]
    operation_id: str

    def matches(self, dataset_id: str, plan: Mapping[str, Any]) -> bool:
        """Whether this attempt already describes exactly this request."""

        return self.dataset_id == dataset_id and self.plan == dict(plan)


def new_operation_id() -> str:
    """A fresh identifier the backend accepts: 32 hex characters."""

    return uuid4().hex


def new_attempt(dataset_id: str, plan: Mapping[str, Any]) -> Attempt:
    """Start a genuinely new Apply attempt with a new identifier."""

    return Attempt(
        dataset_id=dataset_id,
        plan=dict(plan),
        operation_id=new_operation_id(),
    )


def ensure_attempt(
    current: Attempt | None,
    dataset_id: str,
    plan: Mapping[str, Any],
) -> tuple[Attempt, bool]:
    """Return the attempt to use and whether it was newly created.

    A retry of the same request keeps its identifier. A different plan or a
    different source dataset is a different logical Apply, so it gets a new one.
    """

    if isinstance(current, Attempt) and current.matches(dataset_id, plan):
        return current, False
    return new_attempt(dataset_id, plan), True
