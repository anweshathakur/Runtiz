from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseModelAdapter(ABC):
    """Abstract interface for framework-specific model adapters."""

    @abstractmethod
    def load(self, path: Path) -> Any:
        """Load a model and return the loaded model instance."""
        pass

    @abstractmethod
    def unload(self, model: Any) -> None:
        """Release resources associated with a loaded model."""
        pass
