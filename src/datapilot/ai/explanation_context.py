"""Bounded, privacy-preserving result payload for the explanation model.

The explanation model never receives a dataset and never computes anything. It
chooses *coordinates* into an :class:`~datapilot.analysis.results.AnalysisResult`
that the application has already produced, and the application renders the
values. This module projects one result into the smallest payload that still
makes every claim coordinate addressable.

Three properties are load-bearing:

* **Coordinates survive projection.** A shared row keeps the index it has in
  ``result.rows``, and every column keeps its exact result name. A claim the
  model writes therefore validates against the original result with no
  translation step.
* **Nothing sensitive is projected.** The generated statement, bound
  parameters, filter values, evidence prose, and dataset identity are never
  copied. A filter is described by its position, column, and operator only.
* **Limits are enforced, not assumed.** The payload is measured as serialized
  UTF-8, and it either fits ``max_bytes`` or the builder raises. A payload that
  exceeds its budget is never returned.

Engine truncation and payload truncation are separate facts and are reported
separately: the engine may have cut the result (``engine_truncated``), and this
builder may have shared only some of the returned rows
(``payload_truncated``). A model that sees fewer rows than the result contains
must not treat what it sees as the whole result.

This module must stay independent of FastAPI, Streamlit, HTTP clients,
providers, DuckDB, analysis execution, and dataset storage.
"""

from __future__ import annotations

from typing import Any

from datapilot.ai.context import context_size_bytes
from datapilot.analysis.plan import MAX_RESULT_ROWS
from datapilot.analysis.results import AnalysisResult

#: Why the payload does not contain every returned row.
OMISSION_NONE = "none"
OMISSION_ROW_LIMIT = "row_limit"
OMISSION_BYTE_LIMIT = "byte_limit"
OMISSION_AGGREGATES = "aggregates_not_shared"


def _require_bounded_int(
    name: str, value: object, *, minimum: int, maximum: int
) -> int:
    """Return ``value`` as a bounded integer, rejecting bool and non-integers."""

    if not isinstance(value, int) or isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    if value < minimum or value > maximum:
        raise ValueError(f"{name} must be between {minimum} and {maximum}")
    return value


def _columns(result: AnalysisResult) -> list[str]:
    """The result's output column names, in the order the engine produced them.

    They come from the first returned row because ``AnalysisResult`` carries no
    separate output-column field. A result with no rows therefore reports no
    columns, which is accurate: there is nothing to address.
    """

    if not result.rows:
        return []
    return list(result.rows[0].keys())


def _metadata(result: AnalysisResult) -> dict[str, Any]:
    """Everything except the rows, in a fixed key order."""

    grouping = result.date_grouping
    counts: dict[str, Any] = {
        "source_row_count": result.source_row_count,
        "matched_row_count": result.matched_row_count,
        "result_row_count": result.result_row_count,
    }
    if result.input_source != "dataset":
        # Label the counts honestly: they describe the final pipeline step's
        # input, not the stored dataset, unless input_source is "dataset".
        counts["input_source"] = result.input_source
        if result.dataset_row_count is not None:
            counts["dataset_row_count"] = result.dataset_row_count
    return {
        "operation": result.operation,
        "counts": counts,
        "columns": _columns(result),
        "group_by": list(result.group_by),
        "date_grouping": (
            None
            if grouping is None
            else {"column": grouping.column, "granularity": grouping.granularity}
        ),
        "filters": [
            {"index": index, "column": applied.column, "operator": applied.operator}
            for index, applied in enumerate(result.filters_applied)
        ],
        "engine_truncated": result.execution.truncated,
        "row_limit": result.execution.row_limit,
    }


def _assemble(
    metadata: dict[str, Any],
    rows: list[dict[str, Any]],
    *,
    omission: str,
    result_row_count: int,
    share_aggregates: bool,
) -> dict[str, Any]:
    """Join metadata and rows into the payload, in a fixed key order."""

    payload = dict(metadata)
    payload["aggregates_shared"] = share_aggregates
    payload["rows_shared"] = len(rows)
    payload["payload_truncated"] = len(rows) < result_row_count
    payload["omission_reason"] = omission
    payload["rows"] = rows
    return payload


def build_explanation_payload(
    result: AnalysisResult,
    *,
    max_rows: int,
    max_bytes: int,
    share_aggregates: bool,
) -> dict[str, Any]:
    """Project ``result`` into a bounded payload the explanation model can cite.

    ``max_rows`` caps how many returned rows are shared; ``max_bytes`` caps the
    UTF-8 length of the serialized payload. ``share_aggregates=False`` withholds
    result rows entirely, leaving only the counts and filter descriptions that a
    ``count`` or ``filter`` claim needs.

    Raises ``ValueError`` when the mandatory metadata alone cannot fit
    ``max_bytes``. That is deliberate fail-closed behaviour: a truncated payload
    would still be a *lie about which coordinates exist*, so the builder refuses
    rather than returning a partial one.
    """

    _require_bounded_int(
        "max_rows", max_rows, minimum=0, maximum=MAX_RESULT_ROWS
    )
    _require_bounded_int("max_bytes", max_bytes, minimum=1, maximum=2**31 - 1)
    if not isinstance(share_aggregates, bool):
        raise ValueError("share_aggregates must be a boolean")

    metadata = _metadata(result)
    total = result.result_row_count

    # The smallest payload this call could legitimately return: metadata, no
    # rows, and the omission reason that would actually apply. If that does not
    # fit, nothing this builder can produce will fit, so it fails closed.
    if share_aggregates:
        floor_omission = (
            OMISSION_NONE
            if total == 0
            else OMISSION_ROW_LIMIT if max_rows == 0 else OMISSION_BYTE_LIMIT
        )
    else:
        floor_omission = OMISSION_AGGREGATES if result.rows else OMISSION_NONE

    floor = _assemble(
        metadata,
        [],
        omission=floor_omission,
        result_row_count=total,
        share_aggregates=share_aggregates,
    )
    if context_size_bytes(floor) > max_bytes:
        raise ValueError(
            "the explanation payload metadata alone exceeds the byte budget"
        )

    if not share_aggregates:
        return floor

    rows: list[dict[str, Any]] = []
    omission = OMISSION_NONE
    for index, row in enumerate(result.rows):
        if len(rows) >= max_rows:
            omission = OMISSION_ROW_LIMIT
            break
        rows.append({"row": index, "values": dict(row)})
        candidate = _assemble(
            metadata,
            rows,
            omission=OMISSION_NONE,
            result_row_count=total,
            share_aggregates=True,
        )
        if context_size_bytes(candidate) > max_bytes:
            rows.pop()
            omission = OMISSION_BYTE_LIMIT if rows else floor_omission
            break

    payload = _assemble(
        metadata,
        rows,
        omission=omission,
        result_row_count=total,
        share_aggregates=True,
    )
    # A real omission literal is longer than ``none``, so a payload that fitted
    # optimistically may not fit once the reason is recorded. Drop rows until it
    # does. ``floor`` is already known to fit, so this terminates.
    while rows and context_size_bytes(payload) > max_bytes:
        rows.pop()
        omission = OMISSION_BYTE_LIMIT if rows else floor_omission
        payload = _assemble(
            metadata,
            rows,
            omission=omission,
            result_row_count=total,
            share_aggregates=True,
        )

    if context_size_bytes(payload) > max_bytes:  # pragma: no cover - floor guard
        raise ValueError(
            "the explanation payload metadata alone exceeds the byte budget"
        )

    return payload


__all__ = [
    "OMISSION_AGGREGATES",
    "OMISSION_BYTE_LIMIT",
    "OMISSION_NONE",
    "OMISSION_ROW_LIMIT",
    "build_explanation_payload",
]
