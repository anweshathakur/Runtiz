from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pytest
import torch
from sklearn.linear_model import LinearRegression

from runtiz.core.exceptions import InferenceError, ModelNotFoundError
from runtiz.registry import Framework, ModelRegistry
from runtiz.registry.adapters import BaseModelAdapter


class FakeAdapter(BaseModelAdapter):
    """Minimal fake adapter for testing registry inference flow."""

    def __init__(self, *, fail_predict: bool = False) -> None:
        self.fail_predict = fail_predict

    def load(self, path: Path) -> Any:
        return {"model_path": path}

    def unload(self, model: Any) -> None:
        pass

    def predict(self, model: Any, inputs: Any) -> Any:
        if self.fail_predict:
            raise InferenceError("simulated model execution failure")
        return {"prediction": inputs * 2}


# --- Fake-adapter inference tests ---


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


def test_predict_unknown_model_raises_not_found() -> None:
    registry = ModelRegistry(adapters={Framework.PYTORCH: FakeAdapter()})

    with pytest.raises(ModelNotFoundError):
        registry.predict("nonexistent-model", 21)


def test_predict_execution_failure_propagates_inference_error(tmp_path: Path) -> None:
    registry = ModelRegistry(
        adapters={Framework.PYTORCH: FakeAdapter(fail_predict=True)}
    )
    registry.register("failing-model", tmp_path / "failing.pt", Framework.PYTORCH)
    registry.load("failing-model")

    with pytest.raises(InferenceError, match="simulated model execution failure"):
        registry.predict("failing-model", 21)


# --- Real PyTorch inference tests ---


def test_predict_real_pytorch_model(tmp_path: Path) -> None:
    model = torch.nn.Linear(2, 1)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2.0, 3.0]]))
        model.bias.copy_(torch.tensor([1.0]))

    model_path = tmp_path / "linear.pt"
    torch.jit.script(model).save(str(model_path))

    registry = ModelRegistry()
    registry.register("pytorch-linear", model_path, Framework.PYTORCH)
    registry.load("pytorch-linear")

    inputs = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    preds = registry.predict("pytorch-linear", inputs)

    assert isinstance(preds, torch.Tensor)
    assert preds.device.type == "cpu"
    assert not preds.requires_grad
    assert torch.allclose(preds, torch.tensor([[9.0], [19.0]]))


def test_predict_real_pytorch_model_invalid_input_raises_inference_error(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "linear.pt"
    torch.jit.script(torch.nn.Linear(2, 1)).save(str(model_path))

    registry = ModelRegistry()
    registry.register("pytorch-linear", model_path, Framework.PYTORCH)
    registry.load("pytorch-linear")

    with pytest.raises(InferenceError) as exc_info:
        registry.predict("pytorch-linear", torch.ones(1, 5))

    assert isinstance(exc_info.value.__cause__, RuntimeError)


# --- Real scikit-learn inference tests ---


def test_predict_real_sklearn_model(tmp_path: Path) -> None:
    X_train = np.array([[0.0], [1.0], [2.0], [3.0]])
    y_train = np.array([1.0, 3.0, 5.0, 7.0])  # y = 2x + 1
    estimator = LinearRegression().fit(X_train, y_train)

    model_path = tmp_path / "linreg.joblib"
    joblib.dump(estimator, model_path)

    registry = ModelRegistry()
    registry.register("sklearn-linreg", model_path, Framework.SKLEARN)
    registry.load("sklearn-linreg")

    preds = registry.predict("sklearn-linreg", np.array([[4.0], [5.0]]))

    assert isinstance(preds, np.ndarray)
    assert np.allclose(preds, np.array([9.0, 11.0]))


def test_predict_real_sklearn_model_invalid_input_raises_inference_error(
    tmp_path: Path,
) -> None:
    X_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array([1.0, 3.0, 5.0])
    estimator = LinearRegression().fit(X_train, y_train)

    model_path = tmp_path / "linreg.joblib"
    joblib.dump(estimator, model_path)

    registry = ModelRegistry()
    registry.register("sklearn-linreg", model_path, Framework.SKLEARN)
    registry.load("sklearn-linreg")

    with pytest.raises(InferenceError) as exc_info:
        registry.predict("sklearn-linreg", np.array([[1.0, 2.0]]))

    assert isinstance(exc_info.value.__cause__, ValueError)
