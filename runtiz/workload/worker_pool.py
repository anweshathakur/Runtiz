from runtiz.registry.model_registry import ModelRegistry
from runtiz.workload.queue import RequestQueue
from runtiz.workload.worker import Worker


class WorkerPool:
    """Manages a pool of workers processing inference requests."""

    def __init__(
        self,
        num_workers: int,
        queue: RequestQueue,
        registry: ModelRegistry,
    ) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be at least 1.")

        self.num_workers = num_workers
        self.queue = queue
        self.registry = registry
        self.workers: list[Worker] = [
            Worker(queue=queue, registry=registry) for _ in range(num_workers)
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
