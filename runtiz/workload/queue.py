from queue import Queue

from runtiz.workload.request import InferenceRequest


class RequestQueue:
    """Thread-safe FIFO queue for pending inference requests."""

    def __init__(self) -> None:
        self._queue: Queue[InferenceRequest] = Queue()

    def submit(self, request: InferenceRequest) -> None:
        """Add an inference request to the back of the queue."""
        self._queue.put(request)

    def get(self, timeout: float | None = None) -> InferenceRequest:
        """Retrieve and remove the oldest inference request from the queue."""
        return self._queue.get(timeout=timeout)

    def empty(self) -> bool:
        """Return True if the queue currently has no pending requests."""
        return self._queue.empty()

    def size(self) -> int:
        """Return the approximate number of requests currently in the queue."""
        return self._queue.qsize()
