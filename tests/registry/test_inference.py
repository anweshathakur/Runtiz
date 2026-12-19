from pathlib import Path
from typing import Any

import pytest

from runtiz.core.exceptions import InferenceError
from runtiz.registry import Framework, ModelRegistry
from runtiz.registry.adapters import BaseModelAdapter


class FakeAdapter(BaseModelAdapter):
    """Minimal fake adapter for testing registry inference flow."""

    def load(self, path: Path) -> Any:
        return {"model_path": path}

    def unload(self, model: Any) -> None:
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        return {"prediction": inputs * 2}


def test_predict_returns_expected_result(tmp_path: Path) -> None:
    registry = ModelRegistry(adapters={Framework.PYTORCH: FakeAdapter()})
    registry.register("sentiment", tmp_path / "sentiment.pt", Framework.PYTORCH)
    registry.load("sentiment")

    result = registry.predict("sentiment", 21)

    assert result == {"prediction": 42}


def test_predict_unloaded_model_raises_inference_error(tmp_path: Path) -> None:
    registry = ModelRegistry(adapters={Framework.PYTORCH: FakeAdapter()})
    registry.register("sentiment", tmp_path / "sentiment.pt", Framework.PYTORCH)

    with pytest.raises(InferenceError):
        registry.predict("sentiment", 21)
