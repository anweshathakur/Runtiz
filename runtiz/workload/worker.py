from __future__ import annotations

import logging
from queue import Empty
from threading import Event, Thread
from typing import TYPE_CHECKING

from runtiz.registry.model_registry import ModelRegistry
from runtiz.workload.queue import RequestQueue
from runtiz.workload.request import InferenceRequest, RequestStatus

if TYPE_CHECKING:
    from runtiz.monitoring.collector import MetricsCollector

logger = logging.getLogger(__name__)


class Worker:
    """Executes queued inference requests against registered models."""

    def __init__(
        self,
        worker_id: str,
        queue: RequestQueue,
        registry: ModelRegistry,
        metrics: MetricsCollector,
    ) -> None:
        self.worker_id = worker_id
        self.queue = queue
        self.registry = registry
        self.metrics = metrics
        self._stop_event = Event()
        self._thread: Thread | None = None
        self.metrics.register_worker(self.worker_id)

    def process(self, request: InferenceRequest) -> None:
        """Execute a single inference request and record its outcome and metrics."""
        request.mark_running()
        self.metrics.record_worker_request_started(self.worker_id)

        try:
            try:
                result = self.registry.predict(
                    request.model_id,
                    request.inputs,
                )
                request.mark_completed(result)
            except Exception as exc:
                if request.status not in (
                    RequestStatus.COMPLETED,
                    RequestStatus.FAILED,
                ):
                    request.mark_failed(str(exc))
        finally:
            try:
                if request.status in (
                    RequestStatus.COMPLETED,
                    RequestStatus.FAILED,
                ):
                    self.metrics.record_request(request)
            except Exception:
                logger.exception(
                    "Failed to record metrics for request '%s' on worker '%s'.",
                    request.request_id,
                    self.worker_id,
                )
            finally:
                self.metrics.record_worker_request_finished(
                    self.worker_id,
                    failed=request.status is RequestStatus.FAILED,
                )

    def start(self) -> None:
        """Launch the worker loop in a background thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self.metrics.record_worker_started(self.worker_id)
        self._thread = Thread(target=self.run)
        try:
            self._thread.start()
        except Exception:
            self.metrics.record_worker_stopped(self.worker_id)
            self._thread = None
            raise

    def stop(self) -> None:
        """Signal the worker loop to stop after finishing any active request."""
        self._stop_event.set()

    def join(self, timeout: float | None = None) -> None:
        """Wait for the worker thread to terminate."""
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def run(self) -> None:
        """Continuously pull and process requests until stopped."""
        try:
            while not self._stop_event.is_set():
                try:
                    request = self.queue.get(timeout=0.5)
                except Empty:
                    continue

                self.process(request)
        finally:
            self.metrics.record_worker_stopped(self.worker_id)
