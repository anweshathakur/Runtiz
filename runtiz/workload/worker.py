from __future__ import annotations

from queue import Empty
from threading import Event, Thread
from typing import TYPE_CHECKING
import uuid

from runtiz.registry.model_registry import ModelRegistry
from runtiz.workload.queue import RequestQueue
from runtiz.workload.request import InferenceRequest

if TYPE_CHECKING:
    from runtiz.monitoring.collector import MetricsCollector


class Worker:
    """Executes queued inference requests against registered models."""

    def __init__(
        self,
        queue: RequestQueue,
        registry: ModelRegistry,
        worker_id: str | None = None,
        metrics: MetricsCollector | None = None,
    ) -> None:
        self.queue = queue
        self.registry = registry
        self.worker_id: str = worker_id or f"worker-{uuid.uuid4().hex[:8]}"
        self._metrics = metrics
        self._stop_event = Event()
        self._thread: Thread | None = None
        self._started_via_start = False

        if self._metrics is not None:
            self._metrics.register_worker(self.worker_id)

    def process(self, request: InferenceRequest) -> None:
        """Execute a single inference request and record its outcome and metrics."""
        request.mark_running()
        if self._metrics is not None:
            self._metrics.record_worker_request_started(self.worker_id)

        failed = False
        try:
            result = self.registry.predict(request.model_id, request.inputs)
        except Exception as exc:
            failed = True
            request.mark_failed(str(exc))
        else:
            request.mark_completed(result)
        finally:
            if self._metrics is not None:
                self._metrics.record_worker_request_finished(
                    self.worker_id,
                    failed=failed,
                )
                self._metrics.record_request(request)

    def start(self) -> None:
        """Launch the worker loop in a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._started_via_start = True
        if self._metrics is not None:
            self._metrics.record_worker_started(self.worker_id)
        self._thread = Thread(target=self.run)
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker loop to stop after finishing any active request."""
        self._stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the worker thread to terminate."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def run(self) -> None:
        """Continuously pull and process requests until stopped."""
        if self._metrics is not None and not self._started_via_start:
            self._metrics.record_worker_started(self.worker_id)
        try:
            while not self._stop_event.is_set():
                try:
                    request = self.queue.get(timeout=0.5)
                except Empty:
                    continue

                self.process(request)
        finally:
            self._started_via_start = False
            if self._metrics is not None:
                self._metrics.record_worker_stopped(self.worker_id)
