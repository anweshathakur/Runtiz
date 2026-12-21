from dataclasses import dataclass
from threading import Lock

from runtiz.monitoring.models import ModelMetricsSnapshot, ModelMetricsState
from runtiz.workload.request import InferenceRequest, RequestStatus


@dataclass(frozen=True)
class MetricsSnapshot:
    """Immutable point-in-time view of aggregated global runtime metrics."""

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
    """Thread-safe aggregator for global and per-model request metrics."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._total_requests: int = 0
        self._completed_requests: int = 0
        self._failed_requests: int = 0
        self._total_queue_wait: float = 0.0
        self._total_inference_time: float = 0.0
        self._total_request_time: float = 0.0
        self._queue_wait_count: int = 0
        self._inference_time_count: int = 0
        self._request_time_count: int = 0
        self._recorded_request_ids: set[str] = set()
        self._model_metrics: dict[str, ModelMetricsState] = {}

    def record_request(self, request: InferenceRequest) -> None:
        """Record metrics from a finished (COMPLETED or FAILED) request.

        Validates terminal status and all three timing measurements before
        marking the request ID as recorded. Global and per-model updates
        happen atomically under the same lock, and duplicate request IDs are
        ignored both globally and per model.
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

            model_state = self._model_metrics.get(request.model_id)
            if model_state is None:
                model_state = ModelMetricsState(model_id=request.model_id)
                self._model_metrics[request.model_id] = model_state
            model_state.total_requests += 1

            if request.status is RequestStatus.COMPLETED:
                self._completed_requests += 1
                model_state.completed_requests += 1
            else:
                self._failed_requests += 1
                model_state.failed_requests += 1

            self._total_queue_wait += queue_wait
            self._queue_wait_count += 1
            self._total_inference_time += inference_latency
            self._inference_time_count += 1
            self._total_request_time += total_latency
            self._request_time_count += 1

            model_state.total_queue_wait += queue_wait
            model_state.queue_wait_count += 1
            model_state.total_inference_time += inference_latency
            model_state.inference_time_count += 1
            model_state.total_request_time += total_latency
            model_state.request_time_count += 1

    def snapshot(self) -> MetricsSnapshot:
        """Return a consistent, immutable snapshot of global metrics."""
        with self._lock:
            avg_queue_wait = (
                self._total_queue_wait / self._queue_wait_count
                if self._queue_wait_count > 0
                else 0.0
            )
            avg_inference_latency = (
                self._total_inference_time / self._inference_time_count
                if self._inference_time_count > 0
                else 0.0
            )
            avg_total_latency = (
                self._total_request_time / self._request_time_count
                if self._request_time_count > 0
                else 0.0
            )
            success_rate = (
                self._completed_requests / self._total_requests
                if self._total_requests > 0
                else 0.0
            )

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

    def get_model_metrics(self, model_id: str) -> ModelMetricsSnapshot:
        """Return an immutable metrics snapshot for a single model.

        Raises KeyError if no metrics have been recorded for model_id.
        """
        with self._lock:
            state = self._model_metrics.get(model_id)
            if state is None:
                raise KeyError(f"No metrics recorded for model '{model_id}'.")
            return state.to_snapshot()

    def get_all_model_metrics(self) -> dict[str, ModelMetricsSnapshot]:
        """Return immutable metrics snapshots for all observed models."""
        with self._lock:
            return {
                model_id: state.to_snapshot()
                for model_id, state in self._model_metrics.items()
            }

    def reset(self) -> None:
        """Clear all global metrics, per-model metrics, and deduplication state."""
        with self._lock:
            self._total_requests = 0
            self._completed_requests = 0
            self._failed_requests = 0
            self._total_queue_wait = 0.0
            self._total_inference_time = 0.0
            self._total_request_time = 0.0
            self._queue_wait_count = 0
            self._inference_time_count = 0
            self._request_time_count = 0
            self._recorded_request_ids.clear()
            self._model_metrics.clear()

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
            if self._queue_wait_count == 0:
                return 0.0
            return self._total_queue_wait / self._queue_wait_count

    @property
    def avg_inference_latency(self) -> float:
        with self._lock:
            if self._inference_time_count == 0:
                return 0.0
            return self._total_inference_time / self._inference_time_count

    @property
    def avg_total_latency(self) -> float:
        with self._lock:
            if self._request_time_count == 0:
                return 0.0
            return self._total_request_time / self._request_time_count

    @property
    def success_rate(self) -> float:
        with self._lock:
            if self._total_requests == 0:
                return 0.0
            return self._completed_requests / self._total_requests
