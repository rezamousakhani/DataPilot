"""Deterministic execution of validated analysis plans.

The engine is the only component that touches a query engine. It opens a fresh
in-memory DuckDB connection per analysis, registers the dataset as a relation,
and runs statements produced by :mod:`datapilot.analysis.compiler`.

DuckDB is configured to be inert:

* ``enable_external_access=false`` blocks reading files, writing files, and
  network access (verified against ``read_csv_auto`` and ``COPY``).
* ``autoinstall_known_extensions`` / ``autoload_known_extensions`` /
  ``allow_unsigned_extensions`` are all disabled, so no extension can be
  loaded.
* ``threads=1`` and a bounded ``memory_limit`` keep one analysis from
  monopolising the process.

Connection ownership and the time budget
----------------------------------------
A DuckDB connection is created and closed **on the same worker thread** that
runs the statements. The caller never closes a connection. This is what makes
the timeout safe: when the budget expires the caller interrupts the connection
and waits a grace period, but if the worker is still alive the connection stays
owned by that worker and is released by it when the statement finally returns.
Closing from the caller would race a still-running query.

One deadline covers the work that runs on the worker: the main statement and
the matching-row count. Internal queries do not each receive a fresh timeout.
The deadline is calculated before column description, plan validation,
compilation and frame preparation, so those steps consume the same budget.
They run synchronously on the calling thread and cannot be interrupted by the
watchdog. If preprocessing finishes after the deadline, the worker-backed
query phase may never start and the request times out immediately. The
configured timeout is therefore not a hard wall-clock bound on preprocessing;
it bounds only the worker-backed phase. `duration_ms` still covers the whole
operation.

Resource control
----------------
``memory_limit`` bounds DuckDB only. Pandas frames and the prepared copy are
process memory, so a bounded semaphore caps how many analyses (and therefore
how many frames and connections) can be live at once. The cap is
``DATAPILOT_MAX_CONCURRENT_ANALYSES``; a caller that cannot get a slot is told
to retry rather than queued indefinitely.

A slot is a lease (:class:`_SlotLease`). The caller acquires it, then hands it
to the analysis worker when the worker starts. The worker releases it in its own
``finally``, after closing its connection. If the caller times out while the
worker is still alive, the slot stays occupied until that worker terminates, so
the number of live workers can never exceed the configured cap. A slot is never
released merely because the request thread returned.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, Sequence

import duckdb
import numpy as np
import pandas as pd
from pandas.api.types import (
    is_bool_dtype,
    is_datetime64_any_dtype,
    is_float_dtype,
    is_numeric_dtype,
)

from datapilot.analysis.compiler import CompiledQuery, compile_plan
from datapilot.analysis.pipeline import (
    AnalysisPipeline,
    DATASET_SOURCE,
    PipelineStep,
    ValidatedPipelineStep,
    validate_pipeline,
)
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.results import (
    AnalysisPipelineResult,
    AnalysisResult,
    AppliedFilter,
    ExecutionMetadata,
    PipelineExecutionMetadata,
    PipelineStepResult,
)
from datapilot.analysis.validation import ColumnInfo, describe_columns, validate_plan
from datapilot.core.errors import (
    AnalysisCapacityError,
    AnalysisExecutionError,
    AnalysisTimeoutError,
    DataPilotError,
)
from datapilot.core.settings import Settings
from datapilot.data.ingestion import json_safe_value

logger = logging.getLogger(__name__)

_ALLOWED_STATEMENT_HEADS = frozenset({"SELECT", "WITH"})

#: How long the caller waits for an interrupted worker to unwind before it
#: reports the timeout. The worker keeps owning its connection either way.
INTERRUPT_GRACE_SECONDS = 2.0

_SQL_FUNCTION_LABELS: dict[str, str] = {
    "sum": "SUM",
    "average": "AVG",
    "median": "MEDIAN",
    "min": "MIN",
    "max": "MAX",
}


def _null_non_finite(series: pd.Series) -> pd.Series:
    """Treat NaN and infinities as missing, matching JSON serialization.

    Without this, ``SUM`` over a column containing ``inf`` would return ``inf``
    and then serialize as ``null`` — a result that looks like "no data" instead
    of an overflow. Treating non-finite inputs as null keeps data, filters and
    results consistent.
    """

    if not is_float_dtype(series.dtype):
        return series
    values = series.to_numpy(dtype="float64", na_value=np.nan)
    non_finite = ~np.isfinite(values)
    if not non_finite.any():
        return series
    return series.mask(non_finite)


def _prepare_series(series: pd.Series, kind: str) -> pd.Series:
    if kind == "datetime":
        if is_datetime64_any_dtype(series.dtype):
            return series
        return pd.to_datetime(series, errors="coerce", format="mixed")
    if kind == "numeric":
        if is_numeric_dtype(series.dtype) and not is_bool_dtype(series.dtype):
            return _null_non_finite(series)
        return _null_non_finite(pd.to_numeric(series, errors="coerce"))
    if kind == "boolean":
        if isinstance(series.dtype, pd.BooleanDtype):
            return series
        return series.astype("boolean")
    if isinstance(series.dtype, pd.StringDtype):
        return series
    return series.astype("string")


def prepare_frame(
    frame: pd.DataFrame, columns: Sequence[ColumnInfo]
) -> pd.DataFrame:
    """Normalise dtypes so DuckDB type inference is predictable.

    Columns already in the target dtype are reused rather than copied, and the
    frame is assembled without an eager copy. Values that cannot be represented
    in a column's inferred kind become null, matching the ingestion contract for
    unparseable cells.
    """

    prepared = {
        column.name: _prepare_series(frame[column.name], column.kind)
        for column in columns
    }
    return pd.DataFrame(prepared, copy=False)


def _strip_quoted_identifiers(sql: str) -> str:
    """Remove double-quoted sections so guards ignore quoted column text."""

    pieces: list[str] = []
    in_quote = False
    index = 0
    length = len(sql)
    while index < length:
        character = sql[index]
        if character == '"':
            if in_quote and index + 1 < length and sql[index + 1] == '"':
                index += 2
                continue
            in_quote = not in_quote
            index += 1
            continue
        if not in_quote:
            pieces.append(character)
        index += 1
    return "".join(pieces)


def _is_safe_statement(sql: str) -> bool:
    """Structural guard: one read-only statement, no statement separator."""

    stripped = sql.strip()
    if not stripped:
        return False
    unquoted = _strip_quoted_identifiers(stripped)
    if ";" in unquoted:
        return False
    head = unquoted.strip().split(None, 1)[0].upper() if unquoted.strip() else ""
    return head in _ALLOWED_STATEMENT_HEADS


def _fetch_statement(
    connection: duckdb.DuckDBPyConnection,
    sql: str,
    parameters: Sequence[Any],
) -> pd.DataFrame:
    """Run one validated statement on the caller's thread."""

    if not _is_safe_statement(sql):
        raise AnalysisExecutionError("The generated statement was rejected.")
    return connection.execute(sql, list(parameters)).df()


class _SlotLease:
    """One concurrency slot, released exactly once by whichever party holds it.

    Ownership moves from the caller to the analysis worker at thread start and
    never moves back. That is what makes the timeout case safe: if the worker
    outlives the caller's deadline it keeps the slot until it actually
    terminates, so the number of live workers can never exceed
    ``max_concurrent_analyses``.

    :meth:`release` is idempotent and guarded by a lock, so the "worker
    finished at the same moment the caller gave up" race can neither leak the
    slot nor release it twice.
    """

    __slots__ = ("_semaphore", "_lock", "_released")

    def __init__(self, semaphore: threading.BoundedSemaphore) -> None:
        self._semaphore = semaphore
        self._lock = threading.Lock()
        self._released = False

    @property
    def released(self) -> bool:
        with self._lock:
            return self._released

    def release(self) -> bool:
        """Release the slot. Returns True only for the call that released it."""

        with self._lock:
            if self._released:
                return False
            self._released = True
        self._semaphore.release()
        return True


class _AnalysisJob:
    """One analysis bound to one DuckDB connection owned by one worker thread.

    ``run`` executes on the worker thread and is the only place the connection
    is created, used, or closed. The driving thread may call :meth:`interrupt`
    but never touches the connection's lifetime.

    The job also owns the concurrency slot from the moment its worker starts and
    releases it in ``run``'s ``finally``, after the connection is closed. The
    caller therefore never releases a slot for a worker it has handed off.
    """

    def __init__(
        self,
        engine: "AnalysisEngine",
        prepared: pd.DataFrame,
        compiled: CompiledQuery,
        plan: AnalysisPlan,
        source_rows: int,
        lease: _SlotLease | None = None,
    ) -> None:
        self._engine = engine
        self._prepared = prepared
        self._compiled = compiled
        self._plan = plan
        self._source_rows = source_rows
        # Optional so a job can be exercised in isolation; the engine always
        # supplies a lease.
        self._lease = lease

        self._connection: duckdb.DuckDBPyConnection | None = None
        self._result: pd.DataFrame | None = None
        self._matched: int | None = None
        self._error: BaseException | None = None
        self._closed = threading.Event()

    # -- observable state for the driver and for tests ---------------------

    @property
    def result(self) -> pd.DataFrame:
        if self._result is None:  # pragma: no cover - defensive
            raise AnalysisExecutionError("The analysis produced no result.")
        return self._result

    @property
    def matched_rows(self) -> int:
        if self._matched is None:  # pragma: no cover - defensive
            raise AnalysisExecutionError("The analysis produced no row count.")
        return self._matched

    @property
    def connection_closed(self) -> bool:
        """True once the worker has closed (or never opened) its connection."""

        return self._closed.is_set()

    @property
    def slot_released(self) -> bool:
        """True once the concurrency slot has been released."""

        return self._lease is None or self._lease.released

    # -- lifecycle ---------------------------------------------------------

    def interrupt(self) -> None:
        """Ask DuckDB to stop the running statement. Safe to call concurrently."""

        connection = self._connection
        if connection is None:
            return
        try:
            connection.interrupt()
        except Exception:  # the worker may close between the read and the call
            logger.warning("Analysis connection could not be interrupted.")

    def abandon(self) -> None:
        """Release the slot when no worker will run for this job.

        Used when the deadline has already expired, or when the worker thread
        cannot be started. Idempotent, so it is safe even if a worker did start.
        """

        self._release_slot()

    def _release_slot(self) -> None:
        if self._lease is not None:
            self._lease.release()

    def run(self) -> None:
        """Worker-thread entry point. Never raises."""

        connection: duckdb.DuckDBPyConnection | None = None
        try:
            connection = self._engine._connect()
            self._connection = connection
            connection.register("dataset", self._prepared)
            self._result = _fetch_statement(
                connection,
                self._compiled.sql,
                self._compiled.parameters,
            )
            self._matched = self._matching_rows(connection)
        except BaseException as exc:  # noqa: BLE001 - forwarded to the caller
            self._error = exc
        finally:
            self._connection = None
            if connection is not None:
                try:
                    connection.close()
                except Exception:  # pragma: no cover - defensive
                    logger.warning("Analysis connection did not close cleanly.")
            self._closed.set()
            # The slot is released only now, after the connection is gone, so a
            # worker that outlives its caller keeps its slot occupied.
            self._release_slot()

    def raise_if_failed(self) -> None:
        error = self._error
        if error is None:
            return
        if isinstance(error, DataPilotError):
            raise error
        logger.warning("Analysis query failed: %s", type(error).__name__)
        raise AnalysisExecutionError(
            "The analysis query could not be executed."
        ) from error

    # -- queries -----------------------------------------------------------

    def _matching_rows(self, connection: duckdb.DuckDBPyConnection) -> int:
        """Count rows after filters without a redundant scan where possible."""

        if not self._compiled.where_sql:
            # No filters: every stored row matches by definition.
            return self._source_rows

        if self._plan.operation == "count_rows" and self._result is not None:
            # The primary statement already produced the exact count.
            if len(self._result.index) == 1:
                value = self._result.iloc[0, 0]
                return int(value) if value is not None else 0

        statement = f"SELECT COUNT(*) FROM dataset{self._compiled.where_sql}"
        # Consume the complete result: ``fetchone()`` leaves an unfinished
        # result on the shared DuckDB connection, which would make any later
        # statement on that connection fail with a resource-in-use error.
        rows = connection.execute(
            statement, list(self._compiled.where_parameters)
        ).fetchall()
        if not rows:
            return 0
        value = rows[0][0]
        return int(value) if value is not None else 0


@dataclass(frozen=True, slots=True)
class _CompiledPipelineStep:
    """One validated pipeline step plus its compiled statement."""

    validated: ValidatedPipelineStep
    compiled: CompiledQuery


class _PipelineJob:
    """One pipeline bound to one DuckDB connection and one worker thread.

    Every step runs on the same connection and the same concurrency-slot lease.
    A step's bounded output becomes the next step's ``dataset`` relation; a
    truncated step passes only its returned rows downstream.
    """

    def __init__(
        self,
        engine: "AnalysisEngine",
        prepared: pd.DataFrame,
        steps: tuple[_CompiledPipelineStep, ...],
        lease: _SlotLease | None = None,
    ) -> None:
        self._engine = engine
        self._prepared = prepared
        self._steps = steps
        self._lease = lease
        self._connection: duckdb.DuckDBPyConnection | None = None
        self._results: list[PipelineStepResult] = []
        self._error: BaseException | None = None
        self._closed = threading.Event()

    @property
    def results(self) -> tuple[PipelineStepResult, ...]:
        if not self._results:
            raise AnalysisExecutionError("The pipeline produced no result.")
        return tuple(self._results)

    @property
    def connection_closed(self) -> bool:
        return self._closed.is_set()

    @property
    def slot_released(self) -> bool:
        return self._lease is None or self._lease.released

    def interrupt(self) -> None:
        connection = self._connection
        if connection is None:
            return
        try:
            connection.interrupt()
        except Exception:
            logger.warning("Analysis connection could not be interrupted.")

    def abandon(self) -> None:
        if self._lease is not None:
            self._lease.release()

    def run(self) -> None:
        connection: duckdb.DuckDBPyConnection | None = None
        try:
            connection = self._engine._connect()
            self._connection = connection
            frames: dict[str, pd.DataFrame] = {"dataset": self._prepared}
            for item in self._steps:
                step = item.validated.step
                compiled = item.compiled
                input_frame = frames.get(step.input)
                if input_frame is None:  # pragma: no cover - validated earlier
                    raise AnalysisExecutionError(
                        "A pipeline step referenced an unavailable input."
                    )
                connection.register("dataset", input_frame)
                step_started = time.perf_counter()
                raw_frame = _fetch_statement(
                    connection, compiled.sql, compiled.parameters
                )
                source_rows = int(len(input_frame.index))
                matched = self._matching_rows(
                    connection, compiled, step.plan, raw_frame, source_rows
                )
                if compiled.shape == "missing":
                    rows, truncated = _materialize_missing(
                        raw_frame, compiled, step.plan.limit
                    )
                    next_source = pd.DataFrame(
                        rows, columns=list(compiled.output_columns)
                    )
                else:
                    rows, truncated = _materialize(
                        raw_frame, compiled, step.plan.limit
                    )
                    next_source = raw_frame.iloc[: step.plan.limit]
                next_frame = prepare_frame(
                    next_source, item.validated.output_columns
                )
                frames[step.id] = next_frame
                step_duration_ms = (
                    time.perf_counter() - step_started
                ) * 1000.0
                self._results.append(
                    PipelineStepResult(
                        step_id=step.id,
                        input=step.input,
                        operation=step.plan.operation,
                        output_columns=list(compiled.output_columns),
                        columns_used=list(compiled.columns_used),
                        group_by=list(step.plan.group_by),
                        date_grouping=step.plan.date_grouping,
                        filters_applied=[
                            AppliedFilter(
                                column=condition.column,
                                operator=condition.operator,
                            )
                            for condition in step.plan.filters
                        ],
                        source_row_count=source_rows,
                        matched_row_count=matched,
                        result_row_count=len(rows),
                        rows=rows,
                        execution=ExecutionMetadata(
                            duration_ms=round(step_duration_ms, 3),
                            sql=compiled.sql,
                            parameter_count=len(compiled.parameters),
                            row_limit=step.plan.limit,
                            truncated=truncated,
                        ),
                        evidence=_build_evidence(
                            step.plan,
                            compiled,
                            source_rows,
                            matched,
                            truncated,
                            input_source=step.input,
                        ),
                        limitations=_build_limitations(
                            step.plan, matched, truncated
                        ),
                    )
                )
        except BaseException as exc:  # noqa: BLE001 - forwarded to the caller
            self._error = exc
        finally:
            self._connection = None
            if connection is not None:
                try:
                    connection.close()
                except Exception:  # pragma: no cover - defensive
                    logger.warning("Analysis connection did not close cleanly.")
            self._closed.set()
            if self._lease is not None:
                self._lease.release()

    def raise_if_failed(self) -> None:
        error = self._error
        if error is None:
            return
        if isinstance(error, DataPilotError):
            raise error
        logger.warning("Analysis pipeline failed: %s", type(error).__name__)
        raise AnalysisExecutionError(
            "The analysis pipeline could not be executed."
        ) from error

    def _matching_rows(
        self,
        connection: duckdb.DuckDBPyConnection,
        compiled: CompiledQuery,
        plan: AnalysisPlan,
        result_frame: pd.DataFrame,
        source_rows: int,
    ) -> int:
        if not compiled.where_sql:
            return source_rows
        if plan.operation == "count_rows" and len(result_frame.index) == 1:
            value = result_frame.iloc[0, 0]
            return int(value) if value is not None else 0
        statement = f"SELECT COUNT(*) FROM dataset{compiled.where_sql}"
        # Consume the complete result before the next step reuses this
        # connection; an unfinished result blocks ``register`` and ``execute``.
        rows = connection.execute(
            statement, list(compiled.where_parameters)
        ).fetchall()
        if not rows:
            return 0
        value = rows[0][0]
        return int(value) if value is not None else 0


class AnalysisEngine:
    """Run validated analysis plans against a dataset snapshot."""

    def __init__(self, settings: Settings) -> None:
        self._timeout_seconds = float(settings.analysis_timeout_seconds)
        self._memory_limit = f"{settings.analysis_memory_limit_mb}MB"
        self.max_concurrency = settings.max_concurrent_analyses
        self._slots = threading.BoundedSemaphore(self.max_concurrency)

    def execute(
        self,
        dataset_id: str,
        frame: pd.DataFrame,
        plan: AnalysisPlan,
    ) -> AnalysisResult:
        started = time.perf_counter()
        deadline = time.monotonic() + self._timeout_seconds

        columns = describe_columns(frame)
        validate_plan(plan, columns)
        compiled = compile_plan(plan, columns)

        lease = self._acquire_slot()
        handed_off = False
        try:
            prepared = prepare_frame(frame, columns)
            source_rows = int(len(prepared.index))
            job = _AnalysisJob(
                self, prepared, compiled, plan, source_rows, lease
            )
            # From here the job owns the slot: its worker releases it, not us.
            handed_off = True
            self._drive(job, deadline)
            result_frame = job.result
            matched_rows = job.matched_rows
        finally:
            if not handed_off:
                # Preparation failed before any worker existed.
                lease.release()

        duration_ms = (time.perf_counter() - started) * 1000.0

        rows, truncated = (
            _materialize_missing(result_frame, compiled, plan.limit)
            if compiled.shape == "missing"
            else _materialize(result_frame, compiled, plan.limit)
        )

        return AnalysisResult(
            dataset_id=dataset_id,
            operation=plan.operation,
            columns_used=list(compiled.columns_used),
            group_by=list(plan.group_by),
            date_grouping=plan.date_grouping,
            filters_applied=[
                AppliedFilter(
                    column=condition.column,
                    operator=condition.operator,
                )
                for condition in plan.filters
            ],
            source_row_count=source_rows,
            matched_row_count=matched_rows,
            result_row_count=len(rows),
            rows=rows,
            execution=ExecutionMetadata(
                duration_ms=round(duration_ms, 3),
                sql=compiled.sql,
                parameter_count=len(compiled.parameters),
                row_limit=plan.limit,
                truncated=truncated,
            ),
            evidence=_build_evidence(
                plan,
                compiled,
                source_rows,
                matched_rows,
                truncated,
            ),
            limitations=_build_limitations(plan, matched_rows, truncated),
        )

    def execute_pipeline(
        self,
        dataset_id: str,
        frame: pd.DataFrame,
        pipeline: AnalysisPipeline,
    ) -> AnalysisPipelineResult:
        """Validate and execute one bounded multi-step analysis pipeline."""

        started = time.perf_counter()
        deadline = time.monotonic() + self._timeout_seconds

        columns = describe_columns(frame)
        validated = validate_pipeline(pipeline, columns)
        compiled_steps = tuple(
            _CompiledPipelineStep(
                validated=item,
                compiled=compile_plan(item.step.plan, item.input_columns),
            )
            for item in validated
        )

        lease = self._acquire_slot()
        handed_off = False
        try:
            prepared = prepare_frame(frame, columns)
            dataset_row_count = int(len(prepared.index))
            job = _PipelineJob(self, prepared, compiled_steps, lease)
            handed_off = True
            self._drive(job, deadline)
            steps = job.results
        finally:
            if not handed_off:
                lease.release()

        duration_ms = (time.perf_counter() - started) * 1000.0
        truncated = any(step.execution.truncated for step in steps)
        evidence = [
            f"The pipeline executed {len(steps)} sequential step(s) over the "
            "stored dataset snapshot.",
            f"The stored dataset snapshot contains {dataset_row_count} row(s).",
        ]
        for index, step in enumerate(steps, start=1):
            evidence.append(
                f"Step {index} '{step.step_id}' ({step.operation}) read "
                f"'{step.input}' ({step.source_row_count} row(s)) and produced "
                f"{step.result_row_count} row(s)."
            )
        limitations = [
            "Pipeline steps execute deterministically in order; each step "
            "receives only the bounded output of its declared input.",
            "Rows beyond an intermediate step's limit are not passed "
            "downstream.",
        ]
        if truncated:
            limitations.append(
                "At least one step was truncated by its row limit, so later "
                "steps did not see rows beyond that limit."
            )
        return AnalysisPipelineResult(
            dataset_id=dataset_id,
            pipeline_version=pipeline.version,
            final_step_id=steps[-1].step_id,
            final_output_columns=list(steps[-1].output_columns),
            steps=list(steps),
            dataset_row_count=dataset_row_count,
            evidence=evidence,
            limitations=limitations,
            execution=PipelineExecutionMetadata(
                duration_ms=round(duration_ms, 3),
                step_count=len(steps),
                truncated=truncated,
            ),
        )

    def _acquire_slot(self) -> _SlotLease:
        if not self._slots.acquire(blocking=False):
            raise AnalysisCapacityError(
                "The analysis engine is already running the maximum number of "
                "concurrent analyses. Retry shortly."
            )
        return _SlotLease(self._slots)

    def _drive(self, job: _AnalysisJob | _PipelineJob, deadline: float) -> None:
        """Run the job on a worker thread under one overall deadline.

        The caller never releases the job's slot. Either the worker starts and
        owns it from then on, or this method abandons the job before raising.
        Construction always abandons: no thread exists yet. ``start()`` needs
        care because an ``Exception`` proves no OS thread was created, while an
        asynchronous ``BaseException`` can arrive after the worker is running.
        """

        remaining = deadline - time.monotonic()
        if remaining <= 0:
            job.abandon()
            raise AnalysisTimeoutError(
                "The analysis exceeded the configured time limit."
            )

        try:
            worker = threading.Thread(
                target=job.run,
                name="datapilot-analysis",
                daemon=True,
            )
        except BaseException:
            # The constructor runs entirely on the calling thread and fails
            # before any OS thread exists, so no worker can own the slot.
            # Unlike start(), construction has no point at which a live worker
            # could already exist, so even an asynchronous BaseException must
            # hand the slot back here.
            job.abandon()
            raise

        try:
            worker.start()
        except Exception:
            # Every Exception path inside Thread.start() runs *before* the OS
            # thread is created:
            #   * RuntimeError("thread.__init__() not called")
            #   * RuntimeError("threads can only be started once")
            #   * RuntimeError("can't start new thread") from _start_new_thread
            # The only statement after _start_new_thread returns is
            # self._started.wait(), which raises only asynchronous exceptions.
            # So an Exception here proves no worker can run, and the caller
            # still owns the slot.
            job.abandon()
            raise
        except BaseException:
            # Thread.start() blocks in Event.wait() once the OS thread exists.
            # An asynchronous exception (KeyboardInterrupt, SystemExit)
            # delivered there propagates while the worker is already inside
            # _bootstrap -> run(). Releasing the slot here could free it under a
            # live worker, so ownership stays with the worker, which releases it
            # in its own finally after closing its connection. If the
            # interruption landed before the thread was created, the slot is
            # leaked rather than over-committed; that only happens while the
            # process is being torn down, and over-committing is the worse bug.
            logger.warning(
                "Analysis thread start was interrupted before it returned; the "
                "worker, if it was created, keeps its slot until it terminates."
            )
            raise

        worker.join(remaining)

        if not worker.is_alive():
            job.raise_if_failed()
            return

        # The worker may still be opening its connection when the deadline
        # expires, in which case the first interrupt lands on nothing. Keep
        # asking DuckDB to stop until the worker exits or the grace period
        # ends, so a slow connect cannot leave a runaway query behind.
        grace_deadline = time.monotonic() + INTERRUPT_GRACE_SECONDS
        while worker.is_alive() and time.monotonic() < grace_deadline:
            job.interrupt()
            worker.join(0.02)

        if worker.is_alive():
            logger.error(
                "An analysis worker did not stop after interruption. It keeps "
                "its concurrency slot and connection until it terminates; the "
                "slot is released by the worker, never by this caller."
            )
        raise AnalysisTimeoutError(
            "The analysis exceeded the configured time limit."
        )

    def _connect(self) -> duckdb.DuckDBPyConnection:
        try:
            return duckdb.connect(
                ":memory:",
                config={
                    "enable_external_access": "false",
                    "allow_unsigned_extensions": "false",
                    "autoinstall_known_extensions": "false",
                    "autoload_known_extensions": "false",
                    "threads": "1",
                    "memory_limit": self._memory_limit,
                },
            )
        except Exception as exc:  # pragma: no cover - environment failure
            logger.error("Analysis engine could not open a connection.")
            raise AnalysisExecutionError(
                "The analysis engine could not be started."
            ) from exc


def _materialize(
    frame: pd.DataFrame,
    compiled: CompiledQuery,
    limit: int,
) -> tuple[list[dict[str, Any]], bool]:
    actual = tuple(str(name) for name in frame.columns)
    if actual != compiled.output_columns:
        raise AnalysisExecutionError(
            "The analysis result did not match the requested columns."
        )

    records = frame.to_dict(orient="records")
    truncated = len(records) > limit
    rows = [
        {str(key): json_safe_value(value) for key, value in record.items()}
        for record in records[:limit]
    ]
    return rows, truncated


def _materialize_missing(
    frame: pd.DataFrame,
    compiled: CompiledQuery,
    limit: int,
) -> tuple[list[dict[str, Any]], bool]:
    """Reshape the single-row null-count aggregate into one row per column."""

    if len(frame.index) != 1:
        raise AnalysisExecutionError(
            "The missing-value analysis did not return a single row."
        )
    record = frame.iloc[0]
    try:
        total = int(record["__total"])
    except (KeyError, TypeError, ValueError) as exc:
        raise AnalysisExecutionError(
            "The missing-value analysis returned an unexpected shape."
        ) from exc

    rows: list[dict[str, Any]] = []
    for index, name in enumerate(compiled.missing_columns):
        try:
            missing = int(record[f"__m{index}"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AnalysisExecutionError(
                "The missing-value analysis returned an unexpected shape."
            ) from exc
        rows.append(
            {
                "column": name,
                "missing_count": missing,
                "missing_percentage": (100.0 * missing / total) if total else 0.0,
                "total_rows": total,
            }
        )

    truncated = len(rows) > limit
    return rows[:limit], truncated


def _describe_groups(plan: AnalysisPlan) -> str:
    parts = list(plan.group_by)
    if plan.date_grouping is not None:
        parts.append(
            f"{plan.date_grouping.column} truncated to "
            f"{plan.date_grouping.granularity}"
        )
    return ", ".join(parts)


def _build_evidence(
    plan: AnalysisPlan,
    compiled: CompiledQuery,
    source_rows: int,
    matched_rows: int,
    truncated: bool,
    *,
    input_source: str = DATASET_SOURCE,
) -> list[str]:
    if input_source == DATASET_SOURCE:
        input_label = "The stored dataset snapshot"
    else:
        input_label = f"The input from step '{input_source}'"
    evidence = [f"{input_label} contains {source_rows} rows."]

    if plan.filters:
        evidence.append(
            f"{len(plan.filters)} filter(s) were applied; {matched_rows} rows matched."
        )

    if plan.operation == "count_rows":
        evidence.append("COUNT(*) was evaluated over the matching rows.")
    elif plan.operation == "count_distinct":
        evidence.append(
            f'COUNT(DISTINCT "{plan.column}") was evaluated; null values are '
            "excluded by SQL semantics."
        )
    elif plan.operation in {"sum", "average", "median", "min", "max"}:
        label = _SQL_FUNCTION_LABELS[plan.operation]
        evidence.append(
            f'{label} was evaluated over column "{plan.column}".'
        )
    elif plan.operation in {"stddev", "variance"}:
        semantics = "sample" if plan.sample is not False else "population"
        evidence.append(
            f'{plan.operation.upper()} was evaluated over column '
            f'"{plan.column}" with {semantics} denominator; null inputs were '
            "ignored."
        )
    elif plan.operation == "percentile":
        evidence.append(
            f'Percentile {plan.percentile} was evaluated over column '
            f'"{plan.column}" using continuous linear interpolation; null '
            "inputs were ignored."
        )
    elif plan.operation == "correlation":
        evidence.append(
            f'Pearson correlation was evaluated between columns '
            f'"{plan.column}" and "{plan.second_column}" over pairwise '
            "non-null rows."
        )
    elif plan.operation in {"group_by", "top_n"}:
        evidence.append(
            f"Rows were grouped by {_describe_groups(plan)} and "
            f"{len(plan.aggregations)} aggregate(s) were computed."
        )
    elif plan.operation == "missing_values":
        evidence.append(
            "Null counts were computed per column in a single table scan; "
            "percentages are derived from those counts and the matching row total."
        )

    if compiled.order_by:
        ordering = ", ".join(
            f'"{alias}" {direction}' for alias, direction in compiled.order_by
        )
        evidence.append(f"Rows were ordered by {ordering}.")
    elif plan.operation == "missing_values":
        evidence.append("Columns are reported in dataset order.")

    if truncated:
        evidence.append(
            f"The result was truncated to the requested limit of {plan.limit} rows."
        )

    evidence.append(
        "Every value was computed by DuckDB from the stored snapshot; no "
        "language model produced these numbers."
    )
    return evidence


def _build_limitations(
    plan: AnalysisPlan,
    matched_rows: int,
    truncated: bool,
) -> list[str]:
    limitations = [
        "Results describe the stored snapshot of the uploaded file; later "
        "edits to the source file are not reflected.",
        "SQL aggregate semantics apply: null inputs are ignored, and an "
        "aggregate over only null values is reported as null, never as zero.",
        "Non-finite numeric values in the data (NaN and infinity) are treated "
        "as missing, matching how they are serialized.",
        "No forecasting, imputation, outlier removal, or statistical "
        "inference is performed.",
    ]
    if plan.operation in {"stddev", "variance"}:
        is_sample = plan.sample is not False
        minimum = 2 if is_sample else 1
        limitations.append(
            f"{'Sample' if is_sample else 'Population'} {plan.operation} "
            f"requires at least {minimum} non-null numeric value(s); with "
            "insufficient data the result is null, and constant data yields 0."
        )
    if plan.operation == "percentile":
        limitations.append(
            "The percentile uses continuous linear interpolation and requires "
            "at least one non-null numeric value; with no values the result "
            "is null."
        )
    if plan.operation == "correlation":
        limitations.append(
            "Pearson correlation requires at least two pairwise non-null rows "
            "and non-zero variance in both columns; otherwise the result is "
            "null. No p-values, significance tests, or causal claims are "
            "produced."
        )
    if plan.operation == "missing_values":
        limitations.append(
            "Missing values are counted as null cells; empty strings are not "
            "treated as missing."
        )
    if matched_rows == 0:
        limitations.append(
            "No rows matched the filters, so aggregates are reported as null "
            "and grouped results are empty."
        )
    if truncated:
        limitations.append(
            f"The result was limited to {plan.limit} rows; more rows may exist."
        )
    return limitations
