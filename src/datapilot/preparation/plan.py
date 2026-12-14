"""Strict preparation-plan schema: the only data-operation vocabulary.

A preparation plan is a declarative list of deterministic operations. Like an
analysis plan it is deliberately *not* a scripting language: there is no
expression tree, no SQL, no Python, no function name chosen by the caller, and
no free-form predicate. Every field is a closed enum, a column reference, or a
typed scalar, so a plan produced by a language model can be validated without
being trusted.

Validation happens in two layers:

1. This module validates shape and internal consistency: which fields belong to
   which operator, list sizes, uniqueness, finite numbers, and text bounds.
2. :func:`datapilot.preparation.validation.validate_plan` validates the plan
   against a specific dataset, including the schema each later operation sees.

The plan carries an explicit ``version`` so a future vocabulary can be
introduced without silently reinterpreting an old plan. The version is part of
the canonical representation and therefore of the plan hash.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Annotated, Any, Literal, Mapping, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

#: Current preparation vocabulary. A plan with any other version is rejected.
PLAN_VERSION = 1

#: Bounds that keep one plan small and a preview predictable.
MAX_OPERATIONS = 20
MAX_COLUMNS_PER_OPERATION = 50
MAX_FILTER_VALUES = 50
MAX_TEXT_VALUE_CHARS = 1_000

#: Same constraints as ``datapilot.analysis.plan.ColumnName``: column names are
#: matched exactly against the dataset allowlist, and the pattern only rejects
#: control characters so names stay well-formed in logs and prompts.
ColumnName = Annotated[
    str,
    StringConstraints(min_length=1, max_length=128, pattern=r"^[^\x00-\x1f\x7f]+$"),
]

#: A filter or fill value. ``None`` is deliberately absent: a null is expressed
#: with the ``is_null`` / ``not_null`` operators, never as a value.
ScalarValue: TypeAlias = bool | int | float | str

FilterOperator: TypeAlias = Literal[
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
]

_NULL_OPERATORS = frozenset({"is_null", "not_null"})
_LIST_OPERATORS = frozenset({"in", "not_in"})


def _validate_unique_columns(value: list[str] | None) -> list[str] | None:
    """Reject an empty or duplicated column list; ``None`` means "all"."""

    if value is None:
        return None
    if not value:
        raise ValueError("columns must not be empty")
    if len(set(value)) != len(value):
        raise ValueError("columns must be unique")
    return value


def _validate_scalar(value: object) -> None:
    """Reject values that cannot be represented deterministically."""

    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("values must be finite")
    if isinstance(value, str) and len(value) > MAX_TEXT_VALUE_CHARS:
        raise ValueError(
            f"text values must be at most {MAX_TEXT_VALUE_CHARS} characters"
        )


class _Operation(BaseModel):
    """Common strict configuration for every operation."""

    model_config = ConfigDict(extra="forbid", strict=True)


class DropDuplicatesOperation(_Operation):
    """Drop repeated rows, keeping the first occurrence."""

    kind: Literal["drop_duplicates"]
    #: ``None`` compares every column; a list limits the comparison.
    columns: list[ColumnName] | None = Field(
        default=None, max_length=MAX_COLUMNS_PER_OPERATION
    )

    @field_validator("columns")
    @classmethod
    def _unique(cls, value: list[str] | None) -> list[str] | None:
        return _validate_unique_columns(value)


class DropMissingOperation(_Operation):
    """Drop rows with missing values, using an explicit ``any``/``all`` rule."""

    kind: Literal["drop_missing"]
    how: Literal["any", "all"]
    #: ``None`` inspects every column.
    columns: list[ColumnName] | None = Field(
        default=None, max_length=MAX_COLUMNS_PER_OPERATION
    )

    @field_validator("columns")
    @classmethod
    def _unique(cls, value: list[str] | None) -> list[str] | None:
        return _validate_unique_columns(value)


class FillMissingOperation(_Operation):
    """Replace missing values in one column with one scalar."""

    kind: Literal["fill_missing"]
    column: ColumnName
    value: ScalarValue

    @field_validator("value")
    @classmethod
    def _bounded(cls, value: object) -> object:
        _validate_scalar(value)
        return value


class TrimTextOperation(_Operation):
    """Strip leading and trailing whitespace from text columns."""

    kind: Literal["trim_text"]
    columns: list[ColumnName] = Field(
        min_length=1, max_length=MAX_COLUMNS_PER_OPERATION
    )

    @field_validator("columns")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        return _validate_unique_columns(value) or []


class DropColumnsOperation(_Operation):
    """Remove columns by name."""

    kind: Literal["drop_columns"]
    columns: list[ColumnName] = Field(
        min_length=1, max_length=MAX_COLUMNS_PER_OPERATION
    )

    @field_validator("columns")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        return _validate_unique_columns(value) or []


class RenameColumnOperation(_Operation):
    """Rename exactly one column."""

    kind: Literal["rename_column"]
    column: ColumnName
    new_name: ColumnName

    @model_validator(mode="after")
    def _changes_the_name(self) -> "RenameColumnOperation":
        if self.new_name == self.column:
            raise ValueError("new_name must differ from column")
        return self


class FilterRowsOperation(_Operation):
    """Keep rows matching one closed-set comparison."""

    kind: Literal["filter_rows"]
    column: ColumnName
    operator: FilterOperator
    #: Used by the scalar operators (``eq`` … ``lte``) only.
    value: ScalarValue | None = None
    #: Used by ``in`` / ``not_in`` only.
    values: list[ScalarValue] | None = Field(
        default=None, max_length=MAX_FILTER_VALUES
    )

    @model_validator(mode="after")
    def _match_operator_shape(self) -> "FilterRowsOperation":
        if self.operator in _NULL_OPERATORS:
            if self.value is not None or self.values is not None:
                raise ValueError(
                    f"operator {self.operator} takes no value"
                )
            return self

        if self.operator in _LIST_OPERATORS:
            if self.value is not None:
                raise ValueError(f"operator {self.operator} takes values, not value")
            if not self.values:
                raise ValueError(f"operator {self.operator} requires values")
            for candidate in self.values:
                _validate_scalar(candidate)
            return self

        if self.values is not None:
            raise ValueError(f"operator {self.operator} takes value, not values")
        if self.value is None:
            raise ValueError(f"operator {self.operator} requires value")
        _validate_scalar(self.value)
        return self


PreparationOperation: TypeAlias = Annotated[
    DropDuplicatesOperation
    | DropMissingOperation
    | FillMissingOperation
    | TrimTextOperation
    | DropColumnsOperation
    | RenameColumnOperation
    | FilterRowsOperation,
    Field(discriminator="kind"),
]


class PreparationPlan(BaseModel):
    """One ordered, validated sequence of data operations."""

    model_config = ConfigDict(extra="forbid", strict=True)

    version: Literal[1] = PLAN_VERSION
    operations: list[PreparationOperation] = Field(
        min_length=1, max_length=MAX_OPERATIONS
    )


def canonical_payload(plan: PreparationPlan) -> dict[str, Any]:
    """Return the deterministic JSON-shaped form used for hashing.

    ``model_dump`` materialises defaults and optional fields, so two plans that
    differ only in how they were written (omitted vs explicit ``null``) produce
    the same payload. The payload is re-validated before it is returned: a plan
    that cannot round-trip through its own schema is never hashed.
    """

    if not isinstance(plan, PreparationPlan):
        raise TypeError("plan must be a PreparationPlan")
    payload = plan.model_dump(mode="json")
    # Re-parse so an object built by bypassing validation cannot be hashed as
    # if it were a valid plan.
    PreparationPlan.model_validate(payload)
    return payload


def _canonical_text(payload: Mapping[str, Any]) -> str:
    """Serialize a payload with sorted keys, no whitespace, and no NaN."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def canonical_json(plan: PreparationPlan) -> str:
    """Serialize a plan canonically: sorted keys, no whitespace, no NaN."""

    return _canonical_text(canonical_payload(plan))


def canonical_digest(payload: Mapping[str, Any]) -> str:
    """SHA-256 of a canonical payload, independent of key insertion order."""

    return hashlib.sha256(_canonical_text(payload).encode("utf-8")).hexdigest()


def plan_hash(plan: PreparationPlan) -> str:
    """Return the stable SHA-256 of a validated plan.

    The hash covers the plan version and every operation, and never any dataset
    row value, so the same logical plan always hashes the same.
    """

    return canonical_digest(canonical_payload(plan))


__all__ = [
    "MAX_COLUMNS_PER_OPERATION",
    "MAX_FILTER_VALUES",
    "MAX_OPERATIONS",
    "MAX_TEXT_VALUE_CHARS",
    "PLAN_VERSION",
    "ColumnName",
    "DropColumnsOperation",
    "DropDuplicatesOperation",
    "DropMissingOperation",
    "FillMissingOperation",
    "FilterOperator",
    "FilterRowsOperation",
    "PreparationOperation",
    "PreparationPlan",
    "RenameColumnOperation",
    "ScalarValue",
    "TrimTextOperation",
    "canonical_digest",
    "canonical_json",
    "canonical_payload",
    "plan_hash",
]
