"""Concurrency-slot ownership tests for the analysis engine.

The bug these cover: ``execute`` used to release the semaphore in its own
``finally``, so a worker that outlived the caller's deadline freed its slot
while still holding a DataFrame and a DuckDB connection. New analyses could
then exceed ``max_concurrent_analyses``.

All synchronisation here is ``threading.Event`` based, and every blocking test
double is released from fixture teardown so a failed assertion cannot leave a
worker parked forever.
"""

from __future__ import annotations

import threading
import time
from typing import Iterator

import pandas as pd
import pytest

import datapilot.analysis.engine as engine_module
from datapilot.analysis.compiler import compile_plan
from datapilot.analysis.engine import (
    AnalysisEngine,
    _AnalysisJob,
    _SlotLease,
    prepare_frame,
)
from datapilot.analysis.pipeline import AnalysisPipeline, PipelineStep
from datapilot.analysis.plan import AnalysisPlan
from datapilot.analysis.validation import describe_columns
from datapilot.core.errors import (
    AnalysisCapacityError,
    AnalysisExecutionError,
    AnalysisTimeoutError,
)
from datapilot.core.settings import Settings

DATASET_ID = "0123456789abcdef0123456789abcdef"


def _engine(**overrides: object) -> AnalysisEngine:
    return AnalysisEngine(Settings(_env_file=None, **overrides))


def _frame() -> pd.DataFrame:
    return pd.DataFrame({"value": [1, 2, 3]})


def _plan() -> AnalysisPlan:
    return AnalysisPlan(operation="count_rows")


def _live_workers() -> list[threading.Thread]:
    return [t for t in threading.enumerate() if t.name == "datapilot-analysis"]


def _wait_for_free_slot(engine: AnalysisEngine, timeout: float = 5.0) -> bool:
    """Wait until the semaphore has a free permit, without long fixed sleeps."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if engine._slots.acquire(blocking=False):
            engine._slots.release()
            return True
        time.sleep(0.01)
    return False


class _FakeFrame:
    def __init__(self, frame: pd.DataFrame) -> None:
        self._frame = frame

    def df(self) -> pd.DataFrame:
        return self._frame


class _BlockingConnection:
    """A DuckDB stand-in whose query blocks until the test releases it.

    ``interrupt`` is deliberately a no-op so the worker cannot be stopped by
    the engine; only the test decides when it finishes.
    """

    def __init__(
        self,
        started: threading.Event,
        release: threading.Event,
        interrupted: threading.Event,
        rows: int = 3,
    ) -> None:
        self._started = started
        self._release = release
        self._interrupted = interrupted
        self._rows = rows
        self.closed_event = threading.Event()
        self.interrupt_calls = 0
        self.closed = False

    def register(self, _name: str, _frame: pd.DataFrame) -> None:
        return None

    def execute(self, _sql: str, _parameters: object) -> _FakeFrame:
        self._started.set()
        # The timeout is a safety net only; the fixture always releases it.
        self._release.wait(timeout=30.0)
        return _FakeFrame(pd.DataFrame({"row_count": [self._rows]}))

    def interrupt(self) -> None:
        self.interrupt_calls += 1
        self._interrupted.set()

    def close(self) -> None:
        self.closed = True
        self.closed_event.set()


class _BlockingHarness:
    """Events plus a blocking connection, always released during teardown."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()
        self.interrupted = threading.Event()
        self.connection = _BlockingConnection(
            self.started, self.release, self.interrupted
        )

    def attach(self, engine: AnalysisEngine) -> AnalysisEngine:
        engine._connect = lambda: self.connection  # type: ignore[method-assign]
        return engine


@pytest.fixture()
def blocking() -> Iterator[_BlockingHarness]:
    harness = _BlockingHarness()
    try:
        yield harness
    finally:
        # Always unblock, even when an assertion failed mid-test, then wait for
        # the worker to close its connection so no thread outlives the test.
        harness.release.set()
        if harness.started.is_set():
            harness.connection.closed_event.wait(5.0)


# ==========================================================================
# The reported bug: a timed-out worker must keep its slot
# ==========================================================================


def test_timed_out_worker_keeps_its_slot(
    monkeypatch: pytest.MonkeyPatch, blocking: _BlockingHarness
) -> None:
    engine = _engine(max_concurrent_analyses=1, analysis_timeout_seconds=0.2)
    monkeypatch.setattr(engine_module, "INTERRUPT_GRACE_SECONDS", 0.05)
    blocking.attach(engine)

    frame, plan = _frame(), _plan()

    # 1. The first request times out because interruption is ineffective.
    with pytest.raises(AnalysisTimeoutError):
        engine.execute(DATASET_ID, frame, plan)

    assert blocking.started.is_set()
    assert not blocking.release.is_set()

    # 2. The original worker is genuinely still alive...
    assert len(_live_workers()) == 1
    # ...so its slot must still be occupied.
    with pytest.raises(AnalysisCapacityError):
        engine.execute(DATASET_ID, frame, plan)

    # 3. Let the original worker finish.
    blocking.release.set()
    assert _wait_for_free_slot(engine)
    assert blocking.connection.closed is True
    assert _live_workers() == []

    # 4. A new analysis can now acquire the slot and execute successfully.
    result = engine.execute(DATASET_ID, frame, plan)
    assert result.rows == [{"row_count": 3}]


def test_worker_finishing_during_grace_releases_the_slot_exactly_once(
    monkeypatch: pytest.MonkeyPatch, blocking: _BlockingHarness
) -> None:
    """The worker ends inside the grace window: one release, no leak."""

    engine = _engine(max_concurrent_analyses=1, analysis_timeout_seconds=0.15)
    monkeypatch.setattr(engine_module, "INTERRUPT_GRACE_SECONDS", 1.0)
    blocking.attach(engine)

    def finish_during_grace() -> None:
        # Release the worker only once the driver has started interrupting,
        # which is exactly the ownership-handover window.
        blocking.interrupted.wait(5.0)
        blocking.release.set()

    trigger = threading.Thread(target=finish_during_grace, daemon=True)
    trigger.start()
    try:
        with pytest.raises(AnalysisTimeoutError):
            engine.execute(DATASET_ID, _frame(), _plan())
    finally:
        trigger.join(5.0)

    assert blocking.connection.interrupt_calls >= 1
    assert blocking.connection.closed is True

    # Exactly one permit exists. A double release would have raised inside the
    # worker's finally because the semaphore is bounded.
    assert engine._slots.acquire(blocking=False) is True
    assert engine._slots.acquire(blocking=False) is False
    engine._slots.release()


# ==========================================================================
# The lease primitive itself
# ==========================================================================


def test_slot_lease_second_release_is_a_noop() -> None:
    semaphore = threading.BoundedSemaphore(1)
    semaphore.acquire()
    lease = _SlotLease(semaphore)

    assert lease.released is False
    assert lease.release() is True
    assert lease.released is True
    assert lease.release() is False

    assert semaphore.acquire(blocking=False) is True
    assert semaphore.acquire(blocking=False) is False
    semaphore.release()


def test_slot_lease_releases_exactly_once_under_concurrency() -> None:
    semaphore = threading.BoundedSemaphore(1)
    semaphore.acquire()
    lease = _SlotLease(semaphore)

    workers = 8
    barrier = threading.Barrier(workers)
    outcomes: list[bool] = []
    outcomes_lock = threading.Lock()

    def attempt() -> None:
        barrier.wait()
        released = lease.release()
        with outcomes_lock:
            outcomes.append(released)

    threads = [threading.Thread(target=attempt) for _ in range(workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(5.0)

    assert len(outcomes) == workers
    assert outcomes.count(True) == 1
    assert lease.released is True

    # Exactly one permit was restored, never two.
    assert semaphore.acquire(blocking=False) is True
    assert semaphore.acquire(blocking=False) is False
    semaphore.release()


# ==========================================================================
# Thread-start failure paths
# ==========================================================================


class _ThreadingProxy:
    """Expose the real threading module but replace ``Thread``."""

    def __init__(self, real: object, thread_factory: type) -> None:
        self._real = real
        self.Thread = thread_factory

    def __getattr__(self, name: str) -> object:
        return getattr(self._real, name)


def test_slot_released_when_the_worker_thread_cannot_start(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An ``Exception`` from ``Thread.start()`` proves no worker exists."""

    engine = _engine(max_concurrent_analyses=1)

    class _UnstartableThread:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def start(self) -> None:
            raise RuntimeError("can't start new thread")

    monkeypatch.setattr(
        engine_module,
        "threading",
        _ThreadingProxy(threading, _UnstartableThread),
    )

    with pytest.raises(RuntimeError, match="can't start new thread"):
        engine.execute(DATASET_ID, _frame(), _plan())

    assert engine._slots.acquire(blocking=False) is True
    engine._slots.release()


class _AsyncInterruption(BaseException):
    """Stand-in for an asynchronous exception such as KeyboardInterrupt.

    A plain ``BaseException`` subclass is used so the test fails with a normal
    assertion instead of aborting the pytest session the way a real
    ``KeyboardInterrupt`` does.
    """


@pytest.mark.parametrize(
    "constructor_error",
    [
        RuntimeError("cannot construct thread"),
        _AsyncInterruption("cannot construct thread"),
    ],
    ids=["exception", "base-exception"],
)
def test_slot_released_when_the_thread_cannot_be_constructed(
    monkeypatch: pytest.MonkeyPatch,
    constructor_error: BaseException,
) -> None:
    """Construction fails on the caller thread: no worker exists, so abandon.

    ``handed_off`` is already True by the time ``_drive`` runs, so a constructor
    failure used to leak the slot permanently. Construction has no point at
    which a live worker can exist, so even a BaseException must hand it back.
    """

    engine = _engine(max_concurrent_analyses=1)

    class _UnconstructableThread:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            raise constructor_error

    with monkeypatch.context() as patch:
        patch.setattr(
            engine_module,
            "threading",
            _ThreadingProxy(threading, _UnconstructableThread),
        )

        with pytest.raises(type(constructor_error)):
            engine.execute(DATASET_ID, _frame(), _plan())

    # The engine never created an analysis worker.
    assert _live_workers() == []
    # The slot is free again, including in the BaseException case.
    assert engine._slots.acquire(blocking=False) is True
    engine._slots.release()

    # With the real Thread factory restored, analysis works again.
    result = engine.execute(DATASET_ID, _frame(), _plan())
    assert result.rows == [{"row_count": 3}]


class _StartedThenInterruptedThread:
    """Models ``Thread.start()`` raising an async exception after the thread exists.

    This mirrors the real CPython contract: ``start()`` returns only after
    ``self._started.wait()``, and an asynchronous exception delivered while
    blocked there propagates *after* ``_start_new_thread`` already created the
    thread. The worker is therefore running when ``start()`` raises.
    """

    def __init__(self, *_args: object, **kwargs: object) -> None:
        self._target = kwargs.get("target")
        self._name = kwargs.get("name")
        self._daemon = kwargs.get("daemon", False)
        self.inner: threading.Thread | None = None

    def start(self) -> None:
        self.inner = threading.Thread(
            target=self._target, name=self._name, daemon=bool(self._daemon)
        )
        self.inner.start()
        raise _AsyncInterruption("interrupted while waiting for thread start")


def test_async_interruption_during_start_leaves_the_slot_with_the_worker(
    monkeypatch: pytest.MonkeyPatch, blocking: _BlockingHarness
) -> None:
    engine = _engine(max_concurrent_analyses=1, analysis_timeout_seconds=5.0)
    blocking.attach(engine)
    monkeypatch.setattr(
        engine_module,
        "threading",
        _ThreadingProxy(threading, _StartedThenInterruptedThread),
    )

    with pytest.raises(_AsyncInterruption):
        engine.execute(DATASET_ID, _frame(), _plan())

    # The worker really did start, so the slot must still be held.
    assert blocking.started.wait(5.0)
    assert len(_live_workers()) == 1
    with pytest.raises(AnalysisCapacityError):
        engine.execute(DATASET_ID, _frame(), _plan())

    # When the worker finishes it releases the slot, exactly once.
    blocking.release.set()
    assert _wait_for_free_slot(engine)
    assert blocking.connection.closed is True
    assert engine._slots.acquire(blocking=False) is True
    assert engine._slots.acquire(blocking=False) is False
    engine._slots.release()


# ==========================================================================
# Every other path releases the slot exactly once
# ==========================================================================


def test_slot_released_after_a_successful_analysis() -> None:
    engine = _engine(max_concurrent_analyses=1)

    engine.execute(DATASET_ID, _frame(), _plan())

    assert engine._slots.acquire(blocking=False) is True
    engine._slots.release()


def test_slot_released_when_the_worker_connection_cannot_be_created(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    engine = _engine(max_concurrent_analyses=1)

    def cannot_connect() -> None:
        raise RuntimeError("cannot connect")

    monkeypatch.setattr(engine, "_connect", cannot_connect)

    with pytest.raises(AnalysisExecutionError):
        engine.execute(DATASET_ID, _frame(), _plan())

    assert engine._slots.acquire(blocking=False) is True
    engine._slots.release()


def _leased_job(engine: AnalysisEngine, frame: pd.DataFrame) -> _AnalysisJob:
    lease = engine._acquire_slot()
    columns = describe_columns(frame)
    compiled = compile_plan(AnalysisPlan(operation="count_rows"), columns)
    return _AnalysisJob(
        engine,
        prepare_frame(frame, columns),
        compiled,
        AnalysisPlan(operation="count_rows"),
        len(frame),
        lease,
    )


def test_slot_released_when_the_deadline_is_already_expired() -> None:
    engine = _engine(max_concurrent_analyses=1)
    job = _leased_job(engine, _frame())

    with pytest.raises(AnalysisTimeoutError):
        engine._drive(job, time.monotonic() - 1.0)

    assert job.slot_released is True
    assert engine._slots.acquire(blocking=False) is True
    engine._slots.release()


def test_abandon_is_idempotent() -> None:
    engine = _engine(max_concurrent_analyses=1)
    job = _leased_job(engine, _frame())

    job.abandon()
    job.abandon()

    assert job.slot_released is True
    assert engine._slots.acquire(blocking=False) is True
    assert engine._slots.acquire(blocking=False) is False
    engine._slots.release()


# ==========================================================================
# Pipeline timeout, failure, and lease cleanup
# ==========================================================================


class _StepConnection:
    """A fake DuckDB connection that succeeds once, then blocks or fails."""

    def __init__(
        self,
        *,
        block: bool,
        started: threading.Event | None = None,
        release: threading.Event | None = None,
    ) -> None:
        self._block = block
        self._started = started
        self._release = release
        self.calls = 0
        self.closed = False
        self.closed_event = threading.Event()
        self.interrupt_calls = 0

    def register(self, _name: str, _frame: pd.DataFrame) -> None:
        return None

    def execute(self, _sql: str, _parameters: object) -> _FakeFrame:
        self.calls += 1
        if self.calls == 1:
            return _FakeFrame(pd.DataFrame({"row_count": [3]}))
        if self._block:
            assert self._started is not None
            assert self._release is not None
            self._started.set()
            self._release.wait(timeout=30.0)
            return _FakeFrame(pd.DataFrame({"sum_row_count": [3]}))
        raise RuntimeError("second pipeline step failed")

    def interrupt(self) -> None:
        self.interrupt_calls += 1

    def close(self) -> None:
        self.closed = True
        self.closed_event.set()


def _two_step_pipeline() -> AnalysisPipeline:
    return AnalysisPipeline(
        steps=[
            PipelineStep(
                id="first",
                input="dataset",
                plan=AnalysisPlan(operation="count_rows"),
            ),
            PipelineStep(
                id="second",
                input="first",
                plan=AnalysisPlan(operation="sum", column="row_count"),
            ),
        ]
    )


def test_pipeline_timeout_during_a_later_step_keeps_its_slot_until_the_worker_exits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = threading.Event()
    release = threading.Event()
    connection = _StepConnection(
        block=True, started=started, release=release
    )
    engine = _engine(max_concurrent_analyses=1, analysis_timeout_seconds=0.2)
    monkeypatch.setattr(engine_module, "INTERRUPT_GRACE_SECONDS", 0.05)
    engine._connect = lambda: connection  # type: ignore[method-assign]

    try:
        with pytest.raises(AnalysisTimeoutError):
            engine.execute_pipeline(DATASET_ID, _frame(), _two_step_pipeline())

        assert started.is_set()
        assert connection.calls == 2
        # The worker is still blocked in the second step, so it keeps the slot.
        assert len(_live_workers()) == 1
        with pytest.raises(AnalysisCapacityError):
            engine.execute(DATASET_ID, _frame(), _plan())
    finally:
        release.set()
        if started.is_set():
            connection.closed_event.wait(5.0)

    assert connection.closed is True
    assert _wait_for_free_slot(engine)
    assert _live_workers() == []


def test_pipeline_failure_closes_the_connection_and_releases_the_slot() -> None:
    connection = _StepConnection(block=False)
    engine = _engine(max_concurrent_analyses=1)
    engine._connect = lambda: connection  # type: ignore[method-assign]

    with pytest.raises(AnalysisExecutionError):
        engine.execute_pipeline(DATASET_ID, _frame(), _two_step_pipeline())

    assert connection.calls == 2
    assert connection.closed is True
    assert _live_workers() == []
    assert engine._slots.acquire(blocking=False) is True
    engine._slots.release()
