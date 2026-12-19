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
