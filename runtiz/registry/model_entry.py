from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from typing import Any


class ModelStatus(StrEnum):
    """Lifecycle states for a registered model."""

    REGISTERED = "registered"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    FAILED = "failed"


class Framework(StrEnum):
    """Supported ML frameworks for model adapters."""

    PYTORCH = "pytorch"
    SKLEARN = "sklearn"


@dataclass(frozen=True)
class ModelConfig:
    """Immutable identity and static configuration of a registered model."""

    model_id: str
    path: Path
    framework: Framework

    def __post_init__(self) -> None:
        if isinstance(self.path, str):
            object.__setattr__(self, "path", Path(self.path))


@dataclass
class ModelRuntimeState:
    """Mutable runtime state representing a model's in-memory lifecycle."""

    status: ModelStatus = ModelStatus.REGISTERED
    model: Any | None = field(default=None, repr=False)
    error: str | None = None


@dataclass
class ModelEntry:
    """Combines immutable model configuration with mutable runtime state."""

    config: ModelConfig
    runtime: ModelRuntimeState = field(default_factory=ModelRuntimeState)

    @property
    def model_id(self) -> str:
        return self.config.model_id

    @property
    def path(self) -> Path:
        return self.config.path

    @property
    def framework(self) -> Framework:
        return self.config.framework

    @property
    def status(self) -> ModelStatus:
        return self.runtime.status

    @property
    def model(self) -> Any | None:
        return self.runtime.model

    @property
    def error(self) -> str | None:
        return self.runtime.error

    @property
    def is_loaded(self) -> bool:
        return self.runtime.status is ModelStatus.LOADED and self.runtime.model is not None

    def mark_loading(self) -> None:
        """Transition entry to LOADING and clear any previous error."""
        self.runtime.status = ModelStatus.LOADING
        self.runtime.error = None

    def mark_loaded(self, model: Any) -> None:
        """Attach the loaded model instance and mark entry as LOADED."""
        self.runtime.model = model
        self.runtime.status = ModelStatus.LOADED
        self.runtime.error = None

    def mark_unloading(self) -> None:
        """Transition entry to UNLOADING."""
        self.runtime.status = ModelStatus.UNLOADING

    def mark_unloaded(self) -> None:
        """Release the model reference and return entry to REGISTERED."""
        self.runtime.model = None
        self.runtime.status = ModelStatus.REGISTERED
        self.runtime.error = None

    def mark_failed(self, error: str, *, clear_model: bool = True) -> None:
        """Mark entry as FAILED and record the error.

        Set clear_model=False when cleanup fails so the in-memory model
        reference is preserved until cleanup succeeds.
        """
        if clear_model:
            self.runtime.model = None
        self.runtime.status = ModelStatus.FAILED
        self.runtime.error = error
