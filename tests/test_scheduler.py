from pathlib import Path
import time
from typing import Any

import pytest

from runtiz.registry import Framework, ModelRegistry
from runtiz.registry.adapters import BaseModelAdapter
from runtiz.workload import (
    InferenceRequest,
    RequestQueue,
    RequestStatus,
    SchedulingPolicy,
    WorkerPool,
)


class RecordingAdapter(BaseModelAdapter):
    """Fake adapter that records the exact execution order of requests."""

    def __init__(self) -> None:
        self.executed: list[Any] = []

    def load(self, path: Path) -> Any:
        return {"path": path}

    def unload(self, model: Any) -> None:
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        self.executed.append(inputs)
        return f"done:{inputs}"


def test_request_queue_retrieves_requests_in_fifo_order() -> None:
    queue = RequestQueue()

    requests = [
        InferenceRequest(model_id="sentiment", inputs="text-a", request_id="A"),
        InferenceRequest(model_id="sentiment", inputs="text-b", request_id="B"),
        InferenceRequest(model_id="sentiment", inputs="text-c", request_id="C"),
        InferenceRequest(model_id="sentiment", inputs="text-d", request_id="D"),
    ]

    for request in requests:
        queue.submit(request)

    assert queue.size() == 4
    assert not queue.empty()

    retrieved = [queue.get() for _ in range(4)]

    assert [req.request_id for req in retrieved] == ["A", "B", "C", "D"]
    assert queue.empty()
    assert queue.size() == 0


def test_request_queue_fifo_ignores_priority() -> None:
    queue = RequestQueue(policy=SchedulingPolicy.FIFO)

    for req_id, priority in [("A", 1), ("B", 5), ("C", 2), ("D", 5)]:
        queue.submit(
            InferenceRequest(
                model_id="sentiment",
                inputs=req_id,
                priority=priority,
                request_id=req_id,
            )
        )

    retrieved = [queue.get().request_id for _ in range(4)]
    assert retrieved == ["A", "B", "C", "D"]


def test_request_queue_priority_orders_highest_first_with_fifo_tie_breaking() -> None:
    queue = RequestQueue(policy=SchedulingPolicy.PRIORITY)

    for req_id, priority in [("A", 1), ("B", 5), ("C", 2), ("D", 5)]:
        queue.submit(
            InferenceRequest(
                model_id="sentiment",
                inputs=req_id,
                priority=priority,
                request_id=req_id,
            )
        )

    assert queue.size() == 4
    retrieved = [queue.get().request_id for _ in range(4)]

    assert retrieved == ["B", "D", "C", "A"]
    assert queue.empty()


def test_request_queue_priority_handles_negative_and_zero_priorities() -> None:
    queue = RequestQueue(policy=SchedulingPolicy.PRIORITY)

    for req_id, priority in [("low", -2), ("mid1", 0), ("high", 3), ("mid2", 0)]:
        queue.submit(
            InferenceRequest(
                model_id="sentiment",
                inputs=req_id,
                priority=priority,
                request_id=req_id,
            )
        )

    retrieved = [queue.get().request_id for _ in range(4)]
    assert retrieved == ["high", "mid1", "mid2", "low"]


def test_request_queue_rejects_invalid_policy() -> None:
    with pytest.raises(ValueError):
        RequestQueue(policy="fifo")  # type: ignore[arg-type]


def test_worker_pool_executes_priority_queue_in_priority_order() -> None:
    adapter = RecordingAdapter()
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("sentiment", Path("sentiment.pt"), Framework.PYTORCH)
    registry.load("sentiment")

    queue = RequestQueue(policy=SchedulingPolicy.PRIORITY)
    requests = [
        InferenceRequest(model_id="sentiment", inputs="A", priority=1, request_id="A"),
        InferenceRequest(model_id="sentiment", inputs="B", priority=5, request_id="B"),
        InferenceRequest(model_id="sentiment", inputs="C", priority=2, request_id="C"),
        InferenceRequest(model_id="sentiment", inputs="D", priority=5, request_id="D"),
    ]
    for req in requests:
        queue.submit(req)

    pool = WorkerPool(num_workers=1, queue=queue, registry=registry)
    try:
        pool.start()
        deadline = time.monotonic() + 3.0
        while any(r.status is not RequestStatus.COMPLETED for r in requests):
            assert time.monotonic() < deadline
            time.sleep(0.01)
    finally:
        pool.stop()
        pool.join(timeout=2.0)

    assert adapter.executed == ["B", "D", "C", "A"]
    assert [r.result for r in requests] == ["done:A", "done:B", "done:C", "done:D"]
