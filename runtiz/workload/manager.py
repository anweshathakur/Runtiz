from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from runtiz.registry.model_registry import ModelRegistry
from runtiz.workload.queue import RequestQueue, SchedulingPolicy
from runtiz.workload.request import InferenceRequest
from runtiz.workload.worker_pool import WorkerPool

if TYPE_CHECKING:
    from runtiz.monitoring.collector import MetricsCollector

DEFAULT_MAX_AUTO_WORKERS = 4


class WorkloadManager:
    """Internal coordinator for request submission, queueing, and worker execution."""

    def __init__(
        self,
        registry: ModelRegistry,
        num_workers: int | str = "auto",
        policy: SchedulingPolicy = SchedulingPolicy.FIFO,
        metrics: MetricsCollector | None = None,
    ) -> None:
        if not isinstance(policy, SchedulingPolicy):
            raise ValueError(f"Unsupported scheduling policy: {policy!r}")

        if metrics is None:
            from runtiz.monitoring.collector import MetricsCollector

            metrics = MetricsCollector()

        self.registry = registry
        self.policy = policy
        self.num_workers = self._resolve_num_workers(num_workers)
        self.metrics = metrics
        self._queue = RequestQueue(policy=policy)
        self._pool = WorkerPool(
            num_workers=self.num_workers,
            queue=self._queue,
            registry=self.registry,
            metrics=self.metrics,
        )

    @staticmethod
    def _resolve_num_workers(num_workers: int | str) -> int:
        """Validate and resolve worker count from a positive int or 'auto'."""
        if isinstance(num_workers, bool):
            raise ValueError("num_workers must be a positive integer or 'auto'.")

        if num_workers == "auto":
            detected_cpus = os.cpu_count() or 1
            return max(1, min(detected_cpus, DEFAULT_MAX_AUTO_WORKERS))

        if isinstance(num_workers, int):
            if num_workers < 1:
                raise ValueError("num_workers must be a positive integer or 'auto'.")
            return num_workers

        raise ValueError("num_workers must be a positive integer or 'auto'.")

    def start(self) -> None:
        """Start all workers managed by this workload manager."""
        self._pool.start()

    def stop(self) -> None:
        """Signal all managed workers to stop."""
        self._pool.stop()

    def join(self, timeout: float | None = None) -> None:
        """Wait for all managed worker threads to terminate."""
        self._pool.join(timeout=timeout)

    def submit(
        self,
        model_id: str,
        inputs: Any,
        priority: int = 0,
    ) -> InferenceRequest:
        """Create and enqueue an inference request, returning its handle immediately."""
        request = InferenceRequest(
            model_id=model_id,
            inputs=inputs,
            priority=priority,
        )
        self._queue.submit(request)
        return request
