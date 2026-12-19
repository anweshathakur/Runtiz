from queue import Empty
from threading import Event

from runtiz.registry.model_registry import ModelRegistry
from runtiz.workload.queue import RequestQueue
from runtiz.workload.request import InferenceRequest


class Worker:
    """Executes queued inference requests against registered models."""

    def __init__(self, queue: RequestQueue, registry: ModelRegistry) -> None:
        self.queue = queue
        self.registry = registry
        self._stop_event = Event()

    def process(self, request: InferenceRequest) -> None:
        """Execute a single inference request and record its outcome."""
        request.mark_running()
        try:
            result = self.registry.predict(request.model_id, request.inputs)
        except Exception as exc:
            request.mark_failed(str(exc))
            return

        request.mark_completed(result)

    def stop(self) -> None:
        """Signal the worker loop to stop after finishing any active request."""
        self._stop_event.set()

    def run(self) -> None:
        """Continuously pull and process requests until stopped."""
        while not self._stop_event.is_set():
            try:
                request = self.queue.get(timeout=0.5)
            except Empty:
                continue

            self.process(request)
