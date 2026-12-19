from pathlib import Path
from threading import Barrier, Lock, current_thread
import time
from typing import Any

import pytest

from runtiz.registry import Framework, ModelRegistry
from runtiz.registry.adapters import BaseModelAdapter
from runtiz.workload import (
    InferenceRequest,
    RequestQueue,
    RequestStatus,
    Worker,
    WorkerPool,
)


class FakeWorkloadAdapter(BaseModelAdapter):
    """Thread-safe fake adapter for testing WorkerPool concurrency and FIFO order."""

    def __init__(self, *, barrier: Barrier | None = None, delay: float = 0.0) -> None:
        self._barrier = barrier
        self._delay = delay
        self._lock = Lock()
        self.execution_order: list[Any] = []
        self.thread_ids: set[int] = set()

    def load(self, path: Path) -> Any:
        return {"path": path}

    def unload(self, model: Any) -> None:
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        if self._barrier is not None:
            self._barrier.wait(timeout=2.0)
        if self._delay > 0:
            time.sleep(self._delay)
        with self._lock:
            self.execution_order.append(inputs)
            self.thread_ids.add(current_thread().ident or 0)
        return inputs * 2


def _wait_for_requests(
    requests: list[InferenceRequest], timeout: float = 5.0
) -> None:
    deadline = time.monotonic() + timeout
    terminal = {RequestStatus.COMPLETED, RequestStatus.FAILED}
    while any(req.status not in terminal for req in requests):
        if time.monotonic() >= deadline:
            pending = [r.status for r in requests if r.status not in terminal]
            raise TimeoutError(f"Requests did not finish in time: {pending}")
        time.sleep(0.01)


def _make_registry(adapter: BaseModelAdapter) -> ModelRegistry:
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("demo", Path("demo.pt"), Framework.PYTORCH)
    registry.load("demo")
    return registry


def test_worker_pool_creates_expected_number_of_workers() -> None:
    queue = RequestQueue()
    registry = ModelRegistry()

    pool = WorkerPool(num_workers=3, queue=queue, registry=registry)

    assert len(pool.workers) == 3
    assert all(isinstance(worker, Worker) for worker in pool.workers)
    assert len({id(worker) for worker in pool.workers}) == 3
    assert all(
        worker.queue is queue and worker.registry is registry
        for worker in pool.workers
    )


def test_worker_pool_rejects_non_positive_worker_count() -> None:
    queue = RequestQueue()
    registry = ModelRegistry()

    with pytest.raises(ValueError):
        WorkerPool(num_workers=0, queue=queue, registry=registry)


def test_worker_pool_start_launches_all_workers() -> None:
    queue = RequestQueue()
    registry = ModelRegistry()
    pool = WorkerPool(num_workers=3, queue=queue, registry=registry)

    try:
        pool.start()
        assert all(
            worker._thread is not None and worker._thread.is_alive()
            for worker in pool.workers
        )
    finally:
        pool.stop()
        pool.join(timeout=2.0)


def test_worker_pool_stop_signals_all_workers() -> None:
    queue = RequestQueue()
    registry = ModelRegistry()
    pool = WorkerPool(num_workers=3, queue=queue, registry=registry)

    assert all(not worker._stop_event.is_set() for worker in pool.workers)
    pool.stop()
    assert all(worker._stop_event.is_set() for worker in pool.workers)


def test_worker_pool_join_waits_for_all_workers_to_finish() -> None:
    queue = RequestQueue()
    registry = ModelRegistry()
    pool = WorkerPool(num_workers=3, queue=queue, registry=registry)

    pool.start()
    pool.stop()
    pool.join(timeout=2.0)

    assert all(
        worker._thread is not None and not worker._thread.is_alive()
        for worker in pool.workers
    )


def test_worker_pool_fifo_ordering_with_single_worker() -> None:
    adapter = FakeWorkloadAdapter()
    registry = _make_registry(adapter)
    queue = RequestQueue()
    pool = WorkerPool(num_workers=1, queue=queue, registry=registry)

    requests = [InferenceRequest("demo", i) for i in range(5)]
    for req in requests:
        queue.submit(req)

    try:
        pool.start()
        _wait_for_requests(requests)
    finally:
        pool.stop()
        pool.join(timeout=2.0)

    assert adapter.execution_order == [0, 1, 2, 3, 4]
    assert all(req.status is RequestStatus.COMPLETED for req in requests)
    assert [req.result for req in requests] == [0, 2, 4, 6, 8]


def test_worker_pool_integration_concurrent_execution_and_error_isolation() -> None:
    # A 3-party barrier guarantees all 3 workers execute in parallel simultaneously.
    barrier = Barrier(3)
    adapter = FakeWorkloadAdapter(barrier=barrier)
    registry = _make_registry(adapter)
    queue = RequestQueue()
    pool = WorkerPool(num_workers=3, queue=queue, registry=registry)

    parallel_requests = [InferenceRequest("demo", i) for i in range(1, 4)]
    failing_request = InferenceRequest("unknown-model", 99)

    for req in parallel_requests:
        queue.submit(req)
    queue.submit(failing_request)

    try:
        pool.start()
        _wait_for_requests([*parallel_requests, failing_request])
    finally:
        pool.stop()
        pool.join(timeout=2.0)

    assert len(adapter.thread_ids) == 3
    assert all(req.status is RequestStatus.COMPLETED for req in parallel_requests)
    assert [req.result for req in parallel_requests] == [2, 4, 6]
    assert failing_request.status is RequestStatus.FAILED
    assert failing_request.result is None
    assert failing_request.error is not None
    assert "unknown-model" in failing_request.error
    assert queue.empty()
