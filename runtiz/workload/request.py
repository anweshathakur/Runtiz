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
    status: RequestStatus = RequestStatus.PENDING
    result: Any = None
    error: str | None = None

    def mark_running(self) -> None:
        """Transition request to RUNNING."""
        self.status = RequestStatus.RUNNING
        self.error = None

    def mark_completed(self, result: Any) -> None:
        """Store prediction output and transition request to COMPLETED."""
        self.result = result
        self.status = RequestStatus.COMPLETED
        self.error = None

    def mark_failed(self, error: str) -> None:
        """Store error details and transition request to FAILED."""
        self.result = None
        self.status = RequestStatus.FAILED
        self.error = error
