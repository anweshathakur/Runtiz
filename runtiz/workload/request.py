from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any
import uuid


class RequestStatus(Enum):
    """Lifecycle states for an inference request."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass
class InferenceRequest:
    """Represents a single inference request submitted to the workload manager."""

    model_id: str
    inputs: Any
    priority: int = 0
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    submitted_at: float = field(default_factory=time.time)
    submitted_monotonic: float = field(default_factory=time.perf_counter)
    started_at: float | None = None
    completed_at: float | None = None
    status: RequestStatus = RequestStatus.PENDING
    result: Any = None
    error: str | None = None

    @property
    def queue_wait_time(self) -> float | None:
        """Seconds spent waiting in the queue before a worker started execution."""
        if self.started_at is None:
            return None
        return self.started_at - self.submitted_monotonic

    @property
    def inference_latency(self) -> float | None:
        """Seconds spent executing inference inside the worker."""
        if self.started_at is None or self.completed_at is None:
            return None
        return self.completed_at - self.started_at

    @property
    def total_latency(self) -> float | None:
        """Total seconds from submission to completion (success or failure)."""
        if self.completed_at is None:
            return None
        return self.completed_at - self.submitted_monotonic

    def mark_running(self) -> None:
        """Record start time and transition request to RUNNING."""
        self.started_at = time.perf_counter()
        self.error = None
        self.status = RequestStatus.RUNNING

    def mark_completed(self, result: Any) -> None:
        """Record completion time, store prediction output, and mark COMPLETED."""
        self.completed_at = time.perf_counter()
        self.result = result
        self.error = None
        self.status = RequestStatus.COMPLETED

    def mark_failed(self, error: str) -> None:
        """Record completion time, store error details, and mark FAILED."""
        self.completed_at = time.perf_counter()
        self.result = None
        self.error = error
        self.status = RequestStatus.FAILED
