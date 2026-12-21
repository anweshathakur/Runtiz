from dataclasses import dataclass


@dataclass(frozen=True)
class ModelMetricsSnapshot:
    """Immutable point-in-time view of aggregated metrics for a single model."""

    model_id: str
    total_requests: int
    completed_requests: int
    failed_requests: int
    total_inference_time: float
    total_queue_wait: float
    total_request_time: float
    avg_inference_latency: float
    avg_queue_wait: float
    avg_total_latency: float
    success_rate: float


@dataclass
class ModelMetricsState:
    """Internal mutable accumulator for a single model's runtime metrics."""

    model_id: str
    total_requests: int = 0
    completed_requests: int = 0
    failed_requests: int = 0
    total_inference_time: float = 0.0
    total_queue_wait: float = 0.0
    total_request_time: float = 0.0
    queue_wait_count: int = 0
    inference_time_count: int = 0
    request_time_count: int = 0

    def to_snapshot(self) -> ModelMetricsSnapshot:
        """Compute averages and success rate and return a frozen snapshot."""
        avg_queue_wait = (
            self.total_queue_wait / self.queue_wait_count
            if self.queue_wait_count > 0
            else 0.0
        )
        avg_inference_latency = (
            self.total_inference_time / self.inference_time_count
            if self.inference_time_count > 0
            else 0.0
        )
        avg_total_latency = (
            self.total_request_time / self.request_time_count
            if self.request_time_count > 0
            else 0.0
        )
        success_rate = (
            self.completed_requests / self.total_requests
            if self.total_requests > 0
            else 0.0
        )

        return ModelMetricsSnapshot(
            model_id=self.model_id,
            total_requests=self.total_requests,
            completed_requests=self.completed_requests,
            failed_requests=self.failed_requests,
            total_inference_time=self.total_inference_time,
            total_queue_wait=self.total_queue_wait,
            total_request_time=self.total_request_time,
            avg_inference_latency=avg_inference_latency,
            avg_queue_wait=avg_queue_wait,
            avg_total_latency=avg_total_latency,
            success_rate=success_rate,
        )
