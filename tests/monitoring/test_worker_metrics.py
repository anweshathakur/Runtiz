from dataclasses import FrozenInstanceError
from pathlib import Path
from threading import Barrier, Event
import time
from typing import Any

import pytest

from runtiz.core.exceptions import InferenceError
from runtiz.monitoring import MetricsCollector, WorkerMetricsSnapshot
import runtiz.monitoring.collector as collector_module
from runtiz.registry import Framework, ModelRegistry
from runtiz.registry.adapters import BaseModelAdapter
from runtiz.workload import (
    InferenceRequest,
    RequestQueue,
    RequestStatus,
    WorkerPool,
    WorkloadManager,
)


class ControlledAdapter(BaseModelAdapter):
    """Fake adapter supporting blocking barriers and controlled failures."""

    def __init__(
        self,
        *,
        entered_barrier: Barrier | None = None,
        release_event: Event | None = None,
        fail_inputs: set[Any] | None = None,
        delay: float = 0.0,
    ) -> None:
        self._entered_barrier = entered_barrier
        self._release_event = release_event
        self._fail_inputs = fail_inputs or set()
        self._delay = delay

    def load(self, path: Path) -> Any:
        return {"path": path}

    def unload(self, model: Any) -> None:
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        if self._entered_barrier is not None:
            self._entered_barrier.wait(timeout=3.0)
        if self._release_event is not None:
            assert self._release_event.wait(timeout=3.0)
        if self._delay > 0:
            time.sleep(self._delay)
        if inputs in self._fail_inputs:
            raise InferenceError(f"failed on {inputs!r}")
        return f"out:{inputs}"


def _wait_for_requests(
    requests: list[InferenceRequest], timeout: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout
    terminal = {RequestStatus.COMPLETED, RequestStatus.FAILED}
    while any(req.status not in terminal for req in requests):
        if time.monotonic() >= deadline:
            raise TimeoutError("Timed out waiting for requests to complete.")
        time.sleep(0.01)


def test_empty_collector_worker_metrics_defaults() -> None:
    collector = MetricsCollector()
    snap = collector.get_worker_metrics()

    assert isinstance(snap, WorkerMetricsSnapshot)
    assert snap.total_workers == 0
    assert snap.active_workers == 0
    assert snap.idle_workers == 0
    assert snap.total_processed == 0
    assert snap.total_failed == 0
    assert snap.total_busy_time == 0.0
    assert snap.total_alive_time == 0.0
    assert snap.worker_utilization == 0.0
    assert snap.instantaneous_activity == 0.0

    with pytest.raises(FrozenInstanceError):
        snap.active_workers = 5  # type: ignore[misc]


def test_worker_pool_assigns_stable_ids_and_tracks_stopped_idle_stopped() -> None:
    collector = MetricsCollector()
    registry = ModelRegistry()
    queue = RequestQueue()
    pool = WorkerPool(num_workers=3, queue=queue, registry=registry, metrics=collector)

    assert [w.worker_id for w in pool.workers] == ["worker-0", "worker-1", "worker-2"]

    # Before start: all 3 workers registered as STOPPED
    before = collector.get_worker_metrics()
    assert before.total_workers == 3
    assert before.active_workers == 0
    assert before.idle_workers == 0
    assert before.active_workers + before.idle_workers <= before.total_workers

    try:
        pool.start()
        running = collector.get_worker_metrics()
        assert running.total_workers == 3
        assert running.active_workers == 0
        assert running.idle_workers == 3
        assert running.instantaneous_activity == 0.0
    finally:
        pool.stop()
        pool.join(timeout=2.0)

    # After stop + join: all 3 workers STOPPED again
    after = collector.get_worker_metrics()
    assert after.total_workers == 3
    assert after.active_workers == 0
    assert after.idle_workers == 0
    assert after.total_alive_time > 0.0
    assert after.worker_utilization == 0.0


def test_active_vs_idle_workers_during_concurrent_execution() -> None:
    # 2 workers + 1 test thread synchronize at the barrier so we observe
    # exact in-flight active/idle counts deterministically.
    barrier = Barrier(3)
    release = Event()
    adapter = ControlledAdapter(entered_barrier=barrier, release_event=release)
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("demo", Path("demo.pt"), Framework.PYTORCH)
    registry.load("demo")

    collector = MetricsCollector()
    manager = WorkloadManager(registry=registry, num_workers=4, metrics=collector)

    try:
        manager.start()
        r1 = manager.submit("demo", "req-1")
        r2 = manager.submit("demo", "req-2")

        # Wait until both workers are inside adapter.predict()
        barrier.wait(timeout=3.0)

        mid = collector.get_worker_metrics()
        assert mid.total_workers == 4
        assert mid.active_workers == 2
        assert mid.idle_workers == 2
        assert mid.active_workers + mid.idle_workers <= mid.total_workers
        assert mid.instantaneous_activity == pytest.approx(0.5)

        release.set()
        _wait_for_requests([r1, r2])
    finally:
        release.set()
        manager.stop()
        manager.join(timeout=2.0)

    final = collector.get_worker_metrics()
    assert final.total_workers == 4
    assert final.active_workers == 0
    assert final.idle_workers == 0
    assert final.total_processed == 2
    assert final.total_failed == 0


def test_time_based_worker_utilization_differs_from_instantaneous_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(collector_module.time, "perf_counter", lambda: now)

    collector = MetricsCollector()
    for i in range(4):
        collector.register_worker(f"worker-{i}")
        collector.record_worker_started(f"worker-{i}")

    # Workers sit idle for 9 seconds; then 2 of 4 become active for 1 second.
    now = 9.0
    collector.record_worker_request_started("worker-0")
    collector.record_worker_request_started("worker-1")

    now = 10.0
    snap = collector.get_worker_metrics()

    # Instantaneous activity is 2/4 = 50%, while cumulative time utilization
    # is (2 * 1s) / (4 * 10s) = 2 / 40 = 5%.
    assert snap.total_workers == 4
    assert snap.active_workers == 2
    assert snap.idle_workers == 2
    assert snap.instantaneous_activity == pytest.approx(0.5)
    assert snap.total_alive_time == pytest.approx(40.0)
    assert snap.total_busy_time == pytest.approx(2.0)
    assert snap.worker_utilization == pytest.approx(0.05)

    # Finish both requests and stop all workers at t=11.0
    now = 11.0
    collector.record_worker_request_finished("worker-0", failed=False)
    collector.record_worker_request_finished("worker-1", failed=True)
    for i in range(4):
        collector.record_worker_stopped(f"worker-{i}")

    final = collector.get_worker_metrics()
    assert final.active_workers == 0
    assert final.idle_workers == 0
    assert final.total_processed == 2
    assert final.total_failed == 1
    assert final.total_alive_time == pytest.approx(44.0)
    assert final.total_busy_time == pytest.approx(4.0)
    assert final.worker_utilization == pytest.approx(4.0 / 44.0)
    assert final.instantaneous_activity == 0.0


def test_workload_manager_end_to_end_global_model_and_worker_metrics() -> None:
    adapter = ControlledAdapter(fail_inputs={"bad-1", "bad-2"}, delay=0.01)
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("sentiment", Path("s.pt"), Framework.PYTORCH)
    registry.register("embeddings", Path("e.pt"), Framework.PYTORCH)
    registry.load("sentiment")
    registry.load("embeddings")

    manager = WorkloadManager(registry=registry, num_workers=3)

    # Pool initialization: all workers registered as STOPPED
    init_workers = manager.get_worker_metrics()
    assert init_workers.total_workers == 3
    assert init_workers.active_workers == 0
    assert init_workers.idle_workers == 0

    try:
        manager.start()
        requests = [
            manager.submit("sentiment", "ok-1"),
            manager.submit("sentiment", "ok-2"),
            manager.submit("sentiment", "bad-1"),
            manager.submit("embeddings", "ok-3"),
            manager.submit("embeddings", "ok-4"),
            manager.submit("embeddings", "bad-2"),
        ]
        _wait_for_requests(requests)
    finally:
        manager.stop()
        manager.join(timeout=2.0)

    worker_snap = manager.get_worker_metrics()
    global_snap = manager.get_metrics()
    sentiment_snap = manager.get_model_metrics("sentiment")
    embeddings_snap = manager.get_model_metrics("embeddings")
    all_models = manager.get_all_model_metrics()

    assert worker_snap.total_workers == 3
    assert worker_snap.active_workers == 0
    assert worker_snap.idle_workers == 0
    assert worker_snap.total_processed == 6
    assert worker_snap.total_failed == 2
    assert worker_snap.total_processed == (
        global_snap.completed_requests + global_snap.failed_requests
    )
    assert worker_snap.total_busy_time > 0.0
    assert worker_snap.total_busy_time <= worker_snap.total_alive_time
    assert 0.0 < worker_snap.worker_utilization <= 1.0

    assert global_snap.total_requests == 6
    assert global_snap.completed_requests == 4
    assert global_snap.failed_requests == 2
    assert sentiment_snap.total_requests == 3
    assert sentiment_snap.failed_requests == 1
    assert embeddings_snap.total_requests == 3
    assert embeddings_snap.failed_requests == 1
    assert set(all_models.keys()) == {"sentiment", "embeddings"}


def test_worker_start_rolls_back_metrics_if_thread_start_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import runtiz.workload.worker as worker_module

    class FailingThread:
        def __init__(self, target) -> None:
            self.target = target

        def start(self) -> None:
            raise RuntimeError("cannot spawn OS thread")

        def is_alive(self) -> bool:
            return False

    monkeypatch.setattr(worker_module, "Thread", FailingThread)

    collector = MetricsCollector()
    queue = RequestQueue()
    registry = ModelRegistry()
    pool = WorkerPool(num_workers=1, queue=queue, registry=registry, metrics=collector)

    with pytest.raises(RuntimeError, match="cannot spawn OS thread"):
        pool.start()

    snap = collector.get_worker_metrics()
    assert snap.total_workers == 1
    assert snap.active_workers == 0
    assert snap.idle_workers == 0
    assert pool.workers[0]._thread is None


def test_invalid_worker_lifecycle_transitions_raise_value_error() -> None:
    collector = MetricsCollector()
    collector.register_worker("worker-0")

    # Cannot start request, finish request, or stop while STOPPED
    with pytest.raises(ValueError):
        collector.record_worker_request_started("worker-0")
    with pytest.raises(ValueError):
        collector.record_worker_request_finished("worker-0")
    with pytest.raises(ValueError):
        collector.record_worker_stopped("worker-0")

    # STOPPED -> IDLE
    collector.record_worker_started("worker-0")

    # Duplicate start or finishing while IDLE must fail
    with pytest.raises(ValueError):
        collector.record_worker_started("worker-0")
    with pytest.raises(ValueError):
        collector.record_worker_request_finished("worker-0")

    # IDLE -> ACTIVE
    collector.record_worker_request_started("worker-0")

    # Duplicate request start, duplicate worker start, or stopping while ACTIVE must fail
    with pytest.raises(ValueError):
        collector.record_worker_request_started("worker-0")
    with pytest.raises(ValueError):
        collector.record_worker_started("worker-0")
    with pytest.raises(ValueError):
        collector.record_worker_stopped("worker-0")

    # Orderly finish and stop: ACTIVE -> IDLE -> STOPPED
    collector.record_worker_request_finished("worker-0", failed=False)
    collector.record_worker_stopped("worker-0")

    snap = collector.get_worker_metrics()
    assert snap.total_processed == 1
    assert snap.total_failed == 0
    assert snap.active_workers == 0
    assert snap.idle_workers == 0


def test_reset_preserves_registered_workers_and_resets_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    now = 0.0
    monkeypatch.setattr(collector_module.time, "perf_counter", lambda: now)

    collector = MetricsCollector()
    collector.register_worker("worker-0")
    collector.register_worker("worker-1")

    # Start worker-0, process one request, leave worker-0 IDLE and worker-1 STOPPED
    collector.record_worker_started("worker-0")
    now = 2.0
    collector.record_worker_request_started("worker-0")
    now = 3.0
    collector.record_worker_request_finished("worker-0", failed=True)

    before = collector.get_worker_metrics()
    assert before.total_workers == 2
    assert before.idle_workers == 1
    assert before.total_processed == 1
    assert before.total_failed == 1
    assert before.total_busy_time == pytest.approx(1.0)
    assert before.total_alive_time == pytest.approx(3.0)

    # Reset at t=5.0: both workers remain registered, worker-0 remains IDLE,
    # counters and accumulated durations reset to 0.0
    now = 5.0
    collector.reset()
    after_reset = collector.get_worker_metrics()
    assert after_reset.total_workers == 2
    assert after_reset.active_workers == 0
    assert after_reset.idle_workers == 1
    assert after_reset.total_processed == 0
    assert after_reset.total_failed == 0
    assert after_reset.total_busy_time == pytest.approx(0.0)
    assert after_reset.total_alive_time == pytest.approx(0.0)

    # Elapsed alive time resumes cleanly from the reset timestamp
    now = 7.0
    later = collector.get_worker_metrics()
    assert later.total_alive_time == pytest.approx(2.0)


def test_restarting_worker_pool_preserves_ids_and_accumulates_metrics() -> None:
    adapter = ControlledAdapter()
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("demo", Path("demo.pt"), Framework.PYTORCH)
    registry.load("demo")

    collector = MetricsCollector()
    queue = RequestQueue()
    pool = WorkerPool(num_workers=2, queue=queue, registry=registry, metrics=collector)

    for run_idx in range(2):
        req = InferenceRequest("demo", run_idx)
        queue.submit(req)
        pool.start()
        try:
            _wait_for_requests([req])
        finally:
            pool.stop()
            pool.join(timeout=2.0)

    assert [w.worker_id for w in pool.workers] == ["worker-0", "worker-1"]
    snap = collector.get_worker_metrics()
    assert snap.total_workers == 2
    assert snap.total_processed == 2
    assert snap.total_failed == 0
    assert snap.active_workers == 0
    assert snap.idle_workers == 0


def test_worker_closes_activity_and_survives_when_record_request_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = ControlledAdapter()
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("demo", Path("demo.pt"), Framework.PYTORCH)
    registry.load("demo")

    collector = MetricsCollector()
    original_record = collector.record_request
    calls = {"count": 0}

    def flaky_record_request(req: InferenceRequest) -> None:
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("transient monitoring backend failure")
        original_record(req)

    monkeypatch.setattr(collector, "record_request", flaky_record_request)

    manager = WorkloadManager(registry=registry, num_workers=1, metrics=collector)
    try:
        manager.start()
        r1 = manager.submit("demo", "first")
        r2 = manager.submit("demo", "second")
        _wait_for_requests([r1, r2])
    finally:
        manager.stop()
        manager.join(timeout=2.0)

    # Both inferences succeeded even though monitoring failed on r1;
    # worker closed activity after r1, stayed alive, and stopped cleanly.
    assert r1.status is RequestStatus.COMPLETED and r1.result == "out:first"
    assert r2.status is RequestStatus.COMPLETED and r2.result == "out:second"
    worker_snap = manager.get_worker_metrics()
    assert worker_snap.total_processed == 2
    assert worker_snap.total_failed == 0
    assert worker_snap.active_workers == 0
    assert worker_snap.idle_workers == 0
    assert manager.get_metrics().total_requests == 1


def test_worker_recovers_if_mark_completed_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = ControlledAdapter()
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("demo", Path("demo.pt"), Framework.PYTORCH)
    registry.load("demo")

    collector = MetricsCollector()
    queue = RequestQueue()
    pool = WorkerPool(num_workers=1, queue=queue, registry=registry, metrics=collector)

    req = InferenceRequest("demo", "payload")
    monkeypatch.setattr(
        req,
        "mark_completed",
        lambda _result: (_ for _ in ()).throw(RuntimeError("mark_completed error")),
    )
    queue.submit(req)

    try:
        pool.start()
        _wait_for_requests([req])
    finally:
        pool.stop()
        pool.join(timeout=2.0)

    assert req.status is RequestStatus.FAILED
    assert req.error == "mark_completed error"
    worker_snap = collector.get_worker_metrics()
    assert worker_snap.total_processed == 1
    assert worker_snap.total_failed == 1
    assert worker_snap.active_workers == 0
    assert worker_snap.idle_workers == 0
    assert collector.snapshot().failed_requests == 1
