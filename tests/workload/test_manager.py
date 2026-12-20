import os
from pathlib import Path
import time
from typing import Any

import pytest

from runtiz.core.exceptions import InferenceError
from runtiz.registry import Framework, ModelRegistry
from runtiz.registry.adapters import BaseModelAdapter
from runtiz.workload import (
    InferenceRequest,
    RequestStatus,
    SchedulingPolicy,
    WorkloadManager,
)


class FakeManagerAdapter(BaseModelAdapter):
    """Fake adapter recording execution order and supporting simulated failures."""

    def __init__(self, *, fail_on: set[Any] | None = None) -> None:
        self.executed: list[Any] = []
        self._fail_on = fail_on or set()

    def load(self, path: Path) -> Any:
        return {"path": path}

    def unload(self, model: Any) -> None:
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        self.executed.append(inputs)
        if inputs in self._fail_on:
            raise InferenceError(f"failed on input {inputs!r}")
        return f"pred:{inputs}"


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
    registry.register("sentiment", Path("sentiment.pt"), Framework.PYTORCH)
    registry.load("sentiment")
    return registry


def test_auto_worker_count_resolution_caps_at_four(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    registry = ModelRegistry()

    monkeypatch.setattr(os, "cpu_count", lambda: 16)
    mgr_high = WorkloadManager(registry=registry, num_workers="auto")
    assert mgr_high.num_workers == 4
    assert len(mgr_high._pool.workers) == 4

    monkeypatch.setattr(os, "cpu_count", lambda: 2)
    mgr_low = WorkloadManager(registry=registry, num_workers="auto")
    assert mgr_low.num_workers == 2
    assert len(mgr_low._pool.workers) == 2

    monkeypatch.setattr(os, "cpu_count", lambda: None)
    mgr_none = WorkloadManager(registry=registry, num_workers="auto")
    assert mgr_none.num_workers == 1
    assert len(mgr_none._pool.workers) == 1


def test_explicit_worker_count() -> None:
    registry = ModelRegistry()
    manager = WorkloadManager(registry=registry, num_workers=3)

    assert manager.num_workers == 3
    assert len(manager._pool.workers) == 3


@pytest.mark.parametrize("bad_workers", [0, -2, True, False, "fast", 2.5, None])
def test_invalid_num_workers_rejected(bad_workers: Any) -> None:
    registry = ModelRegistry()

    with pytest.raises(ValueError):
        WorkloadManager(registry=registry, num_workers=bad_workers)


def test_invalid_scheduling_policy_rejected() -> None:
    registry = ModelRegistry()

    with pytest.raises(ValueError):
        WorkloadManager(registry=registry, policy="fifo")  # type: ignore[arg-type]


def test_scheduling_policy_configuration_and_priority_execution() -> None:
    adapter = FakeManagerAdapter()
    registry = _make_registry(adapter)
    manager = WorkloadManager(
        registry=registry,
        num_workers=1,
        policy=SchedulingPolicy.PRIORITY,
    )

    assert manager.policy is SchedulingPolicy.PRIORITY
    assert manager._queue.policy is SchedulingPolicy.PRIORITY

    # Enqueue before start() so priority ordering is deterministic
    reqs = [
        manager.submit("sentiment", "A", priority=1),
        manager.submit("sentiment", "B", priority=5),
        manager.submit("sentiment", "C", priority=2),
        manager.submit("sentiment", "D", priority=5),
    ]

    try:
        manager.start()
        _wait_for_requests(reqs)
    finally:
        manager.stop()
        manager.join(timeout=2.0)

    assert adapter.executed == ["B", "D", "C", "A"]
    assert [r.result for r in reqs] == ["pred:A", "pred:B", "pred:C", "pred:D"]


def test_submit_enqueues_without_executing_synchronously() -> None:
    adapter = FakeManagerAdapter()
    registry = _make_registry(adapter)
    manager = WorkloadManager(registry=registry, num_workers=2)

    req = manager.submit("sentiment", "hello", priority=3)

    assert isinstance(req, InferenceRequest)
    assert req.model_id == "sentiment"
    assert req.inputs == "hello"
    assert req.priority == 3
    assert req.status is RequestStatus.PENDING
    assert req.result is None
    assert adapter.executed == []
    assert manager._queue.size() == 1


def test_end_to_end_inference_through_workload_manager() -> None:
    adapter = FakeManagerAdapter()
    registry = _make_registry(adapter)
    manager = WorkloadManager(registry=registry, num_workers=2)

    try:
        manager.start()
        reqs = [manager.submit("sentiment", f"msg-{i}") for i in range(6)]
        _wait_for_requests(reqs)
    finally:
        manager.stop()
        manager.join(timeout=2.0)

    assert all(r.status is RequestStatus.COMPLETED for r in reqs)
    assert [r.result for r in reqs] == [f"pred:msg-{i}" for i in range(6)]
    assert all(r.error is None for r in reqs)


def test_failed_inference_reflected_in_request_status() -> None:
    adapter = FakeManagerAdapter(fail_on={"bad-input"})
    registry = _make_registry(adapter)
    manager = WorkloadManager(registry=registry, num_workers=2)

    try:
        manager.start()
        bad_input_req = manager.submit("sentiment", "bad-input")
        unknown_model_req = manager.submit("missing-model", "ok")
        good_req = manager.submit("sentiment", "good-input")
        _wait_for_requests([bad_input_req, unknown_model_req, good_req])
    finally:
        manager.stop()
        manager.join(timeout=2.0)

    assert bad_input_req.status is RequestStatus.FAILED
    assert bad_input_req.result is None
    assert bad_input_req.error is not None
    assert "bad-input" in bad_input_req.error

    assert unknown_model_req.status is RequestStatus.FAILED
    assert unknown_model_req.result is None
    assert unknown_model_req.error is not None
    assert "missing-model" in unknown_model_req.error

    assert good_req.status is RequestStatus.COMPLETED
    assert good_req.result == "pred:good-input"
    assert good_req.error is None
