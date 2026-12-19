from pathlib import Path
from typing import Any

from runtiz.core.exceptions import InferenceError, ModelLoadError
from runtiz.registry.adapters.base import BaseModelAdapter


class PyTorchAdapter(BaseModelAdapter):
    """Adapter for loading and unloading TorchScript PyTorch models."""

    def load(self, path: Path) -> Any:
        """Load a TorchScript model onto CPU and set it to evaluation mode."""
        try:
            import torch
        except ImportError as exc:
            raise ModelLoadError(
                "PyTorch is not installed. Install 'torch' to load PyTorch models."
            ) from exc

        model_path = Path(path)
        if not model_path.is_file():
            raise ModelLoadError(f"PyTorch model file not found: {model_path}")

        try:
            model = torch.jit.load(str(model_path), map_location="cpu")
            model.eval()
            return model
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load TorchScript model from '{model_path}': {exc}"
            ) from exc

    def unload(self, model: Any) -> None:
        """Release resources associated with a loaded PyTorch model."""
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        """Execute inference on a loaded PyTorch model with gradient tracking disabled."""
        try:
            import torch
        except ImportError as exc:
            raise InferenceError(
                "PyTorch is not installed. Install 'torch' to run PyTorch inference."
            ) from exc

        try:
            with torch.inference_mode():
                return model(inputs)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(
                f"Failed to run PyTorch inference: {exc}"
            ) from exc
