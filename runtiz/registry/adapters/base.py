from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class BaseModelAdapter(ABC):

    @abstractmethod
    def load(self, path: Path) -> Any:
        pass

    @abstractmethod
    def unload(self, model: Any) -> None:
        pass


class PyTorchAdapter(BaseModelAdapter):

    def load(self, path):
        # PyTorch-specific loading logic
        pass

    def unload(self, model):
        # PyTorch-specific cleanup
        pass
class SklearnAdapter(BaseModelAdapter):

    def load(self, path):
        # scikit-learn-specific loading logic
        pass

    def unload(self, model):
        # scikit-learn-specific cleanup
        pass 