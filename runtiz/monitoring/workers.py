from dataclasses import dataclass
from enum import Enum


class WorkerStatus(Enum):
    """Lifecycle states for a worker tracked by MetricsCollector."""

    STOPPED = "stopped"
    IDLE = "idle"
    ACTIVE = "active"


@dataclass(frozen=True)
class WorkerMetricsSnapshot:
    """Immutable point-in-time view of worker pool activity and utilization.

    Metric semantics:
    - `worker_utilization`: aggregate worker-time utilization
      (`total_busy_time / total_alive_time` across all workers, clamped to
      `[0.0, 1.0]`). This measures the fraction of total worker-seconds spent
      processing requests, rather than wall-clock time during which at least
      one worker was busy.
    - `instantaneous_activity`: fraction of configured workers actively
      processing a request at the moment of the snapshot
      (`active_workers / total_workers`, in `[0.0, 1.0]`).
    """

    total_workers: int
    active_workers: int
    idle_workers: int
    total_processed: int
    total_failed: int
    total_busy_time: float
    total_alive_time: float
    worker_utilization: float
    instantaneous_activity: float


@dataclass
class WorkerState:
    """Internal mutable state for a single worker (guarded by collector lock)."""

    worker_id: str
    status: WorkerStatus = WorkerStatus.STOPPED
    processed_requests: int = 0
    failed_requests: int = 0
    alive_time: float = 0.0
    busy_time: float = 0.0
    started_at: float | None = None
    active_since: float | None = None

    def elapsed_alive_time(self, now: float) -> float:
        """Total seconds this worker has been running, including current session."""
        if self.started_at is not None:
            return self.alive_time + max(0.0, now - self.started_at)
        return self.alive_time

    def elapsed_busy_time(self, now: float) -> float:
        """Total seconds this worker has spent processing, including active request."""
        if self.active_since is not None:
            return self.busy_time + max(0.0, now - self.active_since)
        return self.busy_time
