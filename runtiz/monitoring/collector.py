from dataclasses import dataclass
from threading import Lock

from runtiz.workload.request import InferenceRequest, RequestStatus


@dataclass(frozen=True)
class MetricsSnapshot:
    """Immutable point-in-time view of aggregated runtime metrics."""

    total_requests: int
    completed_requests: int
    failed_requests: int
    total_queue_wait: float
    total_inference_time: float
    total_request_time: float
    avg_queue_wait: float
    avg_inference_latency: float
    avg_total_latency: float
    success_rate: float


class MetricsCollector:
    """Thread-safe aggregator for request-level outcomes and latency metrics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._total_requests: int = 0
        self._completed_requests: int = 0
        self._failed_requests: int = 0
        self._total_queue_wait: float = 0.0
        self._total_inference_time: float = 0.0
        self._total_request_time: float = 0.0
        self._recorded_request_ids: set[str] = set()

    def record_request(self, request: InferenceRequest) -> None:
        """Record metrics from a finished (COMPLETED or FAILED) request.

        Validates terminal status and all three timing measurements before
        marking the request ID as recorded. Duplicate submissions of the same
        request_id are ignored to prevent double-counting.
        """
        if request.status not in (RequestStatus.COMPLETED, RequestStatus.FAILED):
            raise ValueError(
                f"Cannot record incomplete request '{request.request_id}' "
                f"in state '{request.status.value}'."
            )

        queue_wait = request.queue_wait_time
        inference_latency = request.inference_latency
        total_latency = request.total_latency

        if queue_wait is None or inference_latency is None or total_latency is None:
            raise ValueError(
                f"Cannot record request '{request.request_id}': "
                "missing required timing measurements."
            )

        with self._lock:
            if request.request_id in self._recorded_request_ids:
                return

            self._recorded_request_ids.add(request.request_id)
            self._total_requests += 1

            if request.status is RequestStatus.COMPLETED:
                self._completed_requests += 1
            else:
                self._failed_requests += 1

            self._total_queue_wait += queue_wait
            self._total_inference_time += inference_latency
            self._total_request_time += total_latency

    def snapshot(self) -> MetricsSnapshot:
        """Return a consistent, immutable snapshot of all metrics."""
        with self._lock:
            if self._total_requests > 0:
                avg_queue_wait = self._total_queue_wait / self._total_requests
                avg_inference_latency = (
                    self._total_inference_time / self._total_requests
                )
                avg_total_latency = self._total_request_time / self._total_requests
                success_rate = self._completed_requests / self._total_requests
            else:
                avg_queue_wait = 0.0
                avg_inference_latency = 0.0
                avg_total_latency = 0.0
                success_rate = 0.0

            return MetricsSnapshot(
                total_requests=self._total_requests,
                completed_requests=self._completed_requests,
                failed_requests=self._failed_requests,
                total_queue_wait=self._total_queue_wait,
                total_inference_time=self._total_inference_time,
                total_request_time=self._total_request_time,
                avg_queue_wait=avg_queue_wait,
                avg_inference_latency=avg_inference_latency,
                avg_total_latency=avg_total_latency,
                success_rate=success_rate,
            )

    def reset(self) -> None:
        """Clear all recorded metrics and deduplication state."""
        with self._lock:
            self._total_requests = 0
            self._completed_requests = 0
            self._failed_requests = 0
            self._total_queue_wait = 0.0
            self._total_inference_time = 0.0
            self._total_request_time = 0.0
            self._recorded_request_ids.clear()

    @property
    def total_requests(self) -> int:
        with self._lock:
            return self._total_requests

    @property
    def completed_requests(self) -> int:
        with self._lock:
            return self._completed_requests

    @property
    def failed_requests(self) -> int:
        with self._lock:
            return self._failed_requests

    @property
    def total_queue_wait(self) -> float:
        with self._lock:
            return self._total_queue_wait

    @property
    def total_inference_time(self) -> float:
        with self._lock:
            return self._total_inference_time

    @property
    def total_request_time(self) -> float:
        with self._lock:
            return self._total_request_time

    @property
    def avg_queue_wait(self) -> float:
        with self._lock:
            if self._total_requests == 0:
                return 0.0
            return self._total_queue_wait / self._total_requests

    @property
    def avg_inference_latency(self) -> float:
        with self._lock:
            if self._total_requests == 0:
                return 0.0
            return self._total_inference_time / self._total_requests

    @property
    def avg_total_latency(self) -> float:
        with self._lock:
            if self._total_requests == 0:
                return 0.0
            return self._total_request_time / self._total_requests

    @property
    def success_rate(self) -> float:
        with self._lock:
            if self._total_requests == 0:
                return 0.0
            return self._completed_requests / self._total_requests
