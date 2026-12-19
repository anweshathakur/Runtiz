from pathlib import Path
from typing import Any

from runtiz.core.exceptions import InferenceError, ModelLoadError
from runtiz.registry.adapters.base import BaseModelAdapter


class SklearnAdapter(BaseModelAdapter):
    """Adapter for loading and unloading scikit-learn models via joblib."""

    def load(self, path: Path) -> Any:
        """Load a serialized scikit-learn estimator from a joblib file.

        Note: joblib uses pickle-based serialization; only load model files
        from trusted sources.
        """
        try:
            import joblib
        except ImportError as exc:
            raise ModelLoadError(
                "joblib is not installed. Install 'joblib' (or 'scikit-learn') to load scikit-learn models."
            ) from exc

        model_path = Path(path)
        if not model_path.is_file():
            raise ModelLoadError(f"scikit-learn model file not found: {model_path}")

        try:
            return joblib.load(model_path)
        except Exception as exc:
            raise ModelLoadError(
                f"Failed to load scikit-learn model from '{model_path}': {exc}"
            ) from exc

    def unload(self, model: Any) -> None:
        """Release resources associated with a loaded scikit-learn model."""
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        """Execute prediction using a loaded scikit-learn estimator."""
        try:
            return model.predict(inputs)
        except InferenceError:
            raise
        except Exception as exc:
            raise InferenceError(
                f"Failed to run scikit-learn inference: {exc}"
            ) from exc
