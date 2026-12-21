from dataclasses import dataclass
from threading import Lock
import time

from runtiz.monitoring.models import ModelMetricsSnapshot, ModelMetricsState
from runtiz.monitoring.workers import WorkerMetricsSnapshot, WorkerState, WorkerStatus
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
    """Thread-safe aggregator for global, per-model, and worker pool metrics."""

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
        self._worker_metrics: dict[str, WorkerState] = {}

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

    # --- Worker lifecycle tracking ---

    def _get_worker_state(self, worker_id: str) -> WorkerState:
        state = self._worker_metrics.get(worker_id)
        if state is None:
            raise ValueError(f"Worker '{worker_id}' is not registered.")
        return state

    def register_worker(self, worker_id: str) -> None:
        """Register a configured worker in STOPPED state (idempotent)."""
        if not worker_id or not worker_id.strip():
            raise ValueError("worker_id must be a non-empty string.")
        with self._lock:
            if worker_id not in self._worker_metrics:
                self._worker_metrics[worker_id] = WorkerState(worker_id=worker_id)

    def record_worker_started(self, worker_id: str) -> None:
        """Transition a worker from STOPPED to IDLE and start its alive-time clock."""
        now = time.perf_counter()
        with self._lock:
            state = self._worker_metrics.get(worker_id)
            if state is None:
                state = WorkerState(worker_id=worker_id)
                self._worker_metrics[worker_id] = state
            if state.status is not WorkerStatus.STOPPED:
                raise ValueError(
                    f"Cannot start worker '{worker_id}' from state '{state.status.value}'."
                )
            state.started_at = now
            state.status = WorkerStatus.IDLE

    def record_worker_request_started(self, worker_id: str) -> None:
        """Transition an IDLE worker to ACTIVE and start its busy-time clock."""
        now = time.perf_counter()
        with self._lock:
            state = self._get_worker_state(worker_id)
            if state.status is not WorkerStatus.IDLE:
                raise ValueError(
                    f"Cannot start request on worker '{worker_id}' in state '{state.status.value}'."
                )
            state.active_since = now
            state.status = WorkerStatus.ACTIVE

    def record_worker_request_finished(
        self,
        worker_id: str,
        *,
        failed: bool = False,
    ) -> None:
        """Transition an ACTIVE worker back to IDLE and accumulate busy time."""
        now = time.perf_counter()
        with self._lock:
            state = self._get_worker_state(worker_id)
            if state.status is not WorkerStatus.ACTIVE or state.active_since is None:
                raise ValueError(
                    f"Cannot finish request on worker '{worker_id}' in state '{state.status.value}'."
                )
            state.busy_time += max(0.0, now - state.active_since)
            state.active_since = None
            state.processed_requests += 1
            if failed:
                state.failed_requests += 1
            state.status = WorkerStatus.IDLE

    def record_worker_stopped(self, worker_id: str) -> None:
        """Transition an IDLE worker to STOPPED and accumulate alive time.

        Enforces orderly shutdown: stopping an ACTIVE worker raises ValueError
        so active request outcomes are never silently dropped.
        """
        now = time.perf_counter()
        with self._lock:
            state = self._get_worker_state(worker_id)
            if state.status is not WorkerStatus.IDLE or state.started_at is None:
                raise ValueError(
                    f"Cannot stop worker '{worker_id}' from state '{state.status.value}'."
                )
            state.alive_time += max(0.0, now - state.started_at)
            state.started_at = None
            state.status = WorkerStatus.STOPPED

    # --- Snapshots & queries ---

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

    def get_worker_metrics(self) -> WorkerMetricsSnapshot:
        """Return an immutable snapshot of pool-level worker activity and utilization."""
        now = time.perf_counter()
        with self._lock:
            total_workers = len(self._worker_metrics)
            active_workers = sum(
                1
                for state in self._worker_metrics.values()
                if state.status is WorkerStatus.ACTIVE
            )
            idle_workers = sum(
                1
                for state in self._worker_metrics.values()
                if state.status is WorkerStatus.IDLE
            )
            total_processed = sum(
                state.processed_requests for state in self._worker_metrics.values()
            )
            total_failed = sum(
                state.failed_requests for state in self._worker_metrics.values()
            )
            total_busy_time = sum(
                state.elapsed_busy_time(now) for state in self._worker_metrics.values()
            )
            total_alive_time = sum(
                state.elapsed_alive_time(now) for state in self._worker_metrics.values()
            )

            instantaneous_activity = (
                active_workers / total_workers if total_workers > 0 else 0.0
            )
            worker_utilization = (
                min(1.0, max(0.0, total_busy_time / total_alive_time))
                if total_alive_time > 0.0
                else 0.0
            )

            return WorkerMetricsSnapshot(
                total_workers=total_workers,
                active_workers=active_workers,
                idle_workers=idle_workers,
                total_processed=total_processed,
                total_failed=total_failed,
                total_busy_time=total_busy_time,
                total_alive_time=total_alive_time,
                worker_utilization=worker_utilization,
                instantaneous_activity=instantaneous_activity,
            )

    def reset(self) -> None:
        """Reset aggregated metrics while preserving registered workers and their live status."""
        now = time.perf_counter()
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

            for state in self._worker_metrics.values():
                state.processed_requests = 0
                state.failed_requests = 0
                state.alive_time = 0.0
                state.busy_time = 0.0
                if state.status in (WorkerStatus.IDLE, WorkerStatus.ACTIVE):
                    state.started_at = now
                else:
                    state.started_at = None
                if state.status is WorkerStatus.ACTIVE:
                    state.active_since = now
                else:
                    state.active_since = None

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
