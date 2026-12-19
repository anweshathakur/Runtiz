from enum import Enum
import itertools
from queue import PriorityQueue, Queue
from threading import Lock

from runtiz.workload.request import InferenceRequest


class SchedulingPolicy(Enum):
    """Supported request scheduling policies."""

    FIFO = "fifo"
    PRIORITY = "priority"


class RequestQueue:
    """Thread-safe queue for pending inference requests supporting FIFO and priority scheduling."""

    def __init__(self, policy: SchedulingPolicy = SchedulingPolicy.FIFO) -> None:
        if not isinstance(policy, SchedulingPolicy):
            raise ValueError(f"Unsupported scheduling policy: {policy!r}")

        self.policy = policy
        self._counter = itertools.count()
        self._counter_lock = Lock()
        self._queue: Queue[InferenceRequest] | PriorityQueue[tuple[int, int, InferenceRequest]] = (
            PriorityQueue() if policy is SchedulingPolicy.PRIORITY else Queue()
        )

    def submit(self, request: InferenceRequest) -> None:
        """Add an inference request to the queue according to the scheduling policy."""
        if self.policy is SchedulingPolicy.PRIORITY:
            with self._counter_lock:
                sequence_number = next(self._counter)
            # Negate priority so higher numeric values are dequeued first;
            # sequence_number preserves FIFO ordering for equal priorities and
            # guarantees InferenceRequest instances are never directly compared.
            self._queue.put((-request.priority, sequence_number, request))
        else:
            self._queue.put(request)

    def get(self, timeout: float | None = None) -> InferenceRequest:
        """Retrieve and remove the next inference request from the queue."""
        item = self._queue.get(timeout=timeout)
        if self.policy is SchedulingPolicy.PRIORITY:
            _, _, request = item
            return request
        return item

    def empty(self) -> bool:
        """Return True if the queue currently has no pending requests."""
        return self._queue.empty()

    def size(self) -> int:
        """Return the approximate number of requests currently in the queue."""
        return self._queue.qsize()
