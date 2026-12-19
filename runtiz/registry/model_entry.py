from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any


class ModelStatus(Enum):
    REGISTERED = "registered"
    LOADING = "loading"
    LOADED = "loaded"
    UNLOADING = "unloading"
    FAILED = "failed"


class Framework(Enum):
    PYTORCH = "pytorch"
    SKLEARN = "sklearn"


@dataclass(frozen=True)
class ModelConfig:
    model_id: str
    path: Path
    framework: Framework


@dataclass
class ModelRuntimeState:
    status: ModelStatus = ModelStatus.REGISTERED
    model: Any | None = None
    error: str | None = None


@dataclass
class ModelEntry:
    config: ModelConfig
    runtime: ModelRuntimeState

    @property
    def status(self) -> ModelStatus:
        return self.runtime.status

    def mark_loading(self) -> None:
        self.runtime.status = ModelStatus.LOADING
        self.runtime.error = None

    def mark_loaded(self, model: Any) -> None:
        self.runtime.model = model
        self.runtime.status = ModelStatus.LOADED
        self.runtime.error = None

    def mark_unloading(self) -> None:
        self.runtime.status = ModelStatus.UNLOADING

    def mark_unloaded(self) -> None:
        self.runtime.model = None
        self.runtime.status = ModelStatus.REGISTERED
        self.runtime.error = None

    def mark_failed(
        self,
        error: str,
        clear_model: bool = True,
    ) -> None:
        self.runtime.status = ModelStatus.FAILED
        self.runtime.error = error
        if clear_model:
            self.runtime.model = None
