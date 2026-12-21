from __future__ import annotations

from typing import TYPE_CHECKING

from runtiz.registry.model_registry import ModelRegistry
from runtiz.workload.queue import RequestQueue
from runtiz.workload.worker import Worker

if TYPE_CHECKING:
    from runtiz.monitoring.collector import MetricsCollector


class WorkerPool:
    """Manages a pool of workers processing inference requests."""

    def __init__(
        self,
        num_workers: int,
        queue: RequestQueue,
        registry: ModelRegistry,
        metrics: MetricsCollector | None = None,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1.")

        if metrics is None:
            from runtiz.monitoring.collector import MetricsCollector

            metrics = MetricsCollector()

        self.num_workers = num_workers
        self.queue = queue
        self.registry = registry
        self.metrics = metrics
        self.workers: list[Worker] = [
            Worker(
                worker_id=f"worker-{i}",
                queue=queue,
                registry=registry,
                metrics=metrics,
            )
            for i in range(num_workers)
        ]

    def start(self) -> None:
        """Start all workers in the pool."""
        for worker in self.workers:
            worker.start()

    def stop(self) -> None:
        """Signal all workers in the pool to stop."""
        for worker in self.workers:
            worker.stop()

    def join(self, timeout: float | None = None) -> None:
        """Wait for all worker threads in the pool to terminate."""
        for worker in self.workers:
            worker.join(timeout=timeout)
