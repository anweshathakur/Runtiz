from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseModelAdapter(ABC):
    """Abstract interface for framework-specific model adapters."""

    @abstractmethod
    def load(self, path: Path) -> Any:
        """Load a model from disk and return the loaded model instance."""
        pass

    @abstractmethod
    def unload(self, model: Any) -> None:
        """Release resources associated with a loaded model."""
        pass

    @abstractmethod
    def predict(self, model: Any, inputs: Any) -> Any:
        """Run inference on a loaded model and return the raw prediction."""
        pass
