import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

from runtiz.core.exceptions import (
    ModelAlreadyRegisteredError,
    ModelLoadError,
    ModelNotFoundError,
    ModelUnloadError,
)
from runtiz.registry import Framework, ModelRegistry, ModelStatus
from runtiz.registry.adapters import BaseModelAdapter


class SpyAdapter(BaseModelAdapter):
    """Test adapter that records lifecycle state observed during load()/unload()."""

    def __init__(
        self,
        *,
        on_unload=None,
        fail_load: bool = False,
        fail_unload: bool = False,
    ) -> None:
        self.loaded_instance = object()
        self.load_calls: list[Path] = []
        self.unload_calls: list[Any] = []
        self._on_unload = on_unload
        self.fail_load = fail_load
        self.fail_unload = fail_unload

    def load(self, path: Path) -> Any:
        self.load_calls.append(path)
        if self.fail_load:
            raise ModelLoadError("load failed")
        return self.loaded_instance

    def unload(self, model: Any) -> None:
        self.unload_calls.append(model)
        if self._on_unload is not None:
            self._on_unload(model)
        if self.fail_unload:
            raise RuntimeError("adapter cleanup exploded")

    def predict(self, model: Any, inputs: Any) -> Any:
        return inputs


def test_unload_loaded_pytorch_model(tmp_path: Path) -> None:
    model_path = tmp_path / "linear.pt"
    scripted = torch.jit.script(torch.nn.Linear(4, 2))
    scripted.save(str(model_path))

    registry = ModelRegistry()
    registry.register("pytorch-linear", model_path, Framework.PYTORCH)

    loaded_entry = registry.load("pytorch-linear")
    assert loaded_entry.runtime.status is ModelStatus.LOADED
    assert loaded_entry.runtime.model is not None

    unloaded_entry = registry.unload("pytorch-linear")
    assert unloaded_entry.runtime.status is ModelStatus.REGISTERED
    assert unloaded_entry.runtime.model is None
    assert unloaded_entry.runtime.error is None


def test_unload_loaded_sklearn_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model_path = tmp_path / "classifier.joblib"
    model_path.write_bytes(b"fake-joblib-payload")

    fake_estimator = {"kind": "DummySklearnEstimator"}
    fake_joblib = types.SimpleNamespace(load=lambda path: fake_estimator)
    monkeypatch.setitem(sys.modules, "joblib", fake_joblib)

    registry = ModelRegistry()
    registry.register("sklearn-clf", model_path, Framework.SKLEARN)

    loaded_entry = registry.load("sklearn-clf")
    assert loaded_entry.runtime.status is ModelStatus.LOADED
    assert loaded_entry.runtime.model is fake_estimator

    unloaded_entry = registry.unload("sklearn-clf")
    assert unloaded_entry.runtime.status is ModelStatus.REGISTERED
    assert unloaded_entry.runtime.model is None
    assert unloaded_entry.runtime.error is None


def test_unload_registered_model_is_noop(tmp_path: Path) -> None:
    spy = SpyAdapter()
    registry = ModelRegistry(adapters={Framework.PYTORCH: spy})
    registry.register("idle-model", tmp_path / "idle.pt", Framework.PYTORCH)

    entry = registry.unload("idle-model")

    assert entry.runtime.status is ModelStatus.REGISTERED
    assert entry.runtime.model is None
    assert entry.runtime.error is None
    assert spy.unload_calls == []


def test_unload_unknown_model_raises_not_found() -> None:
    registry = ModelRegistry()

    with pytest.raises(ModelNotFoundError):
        registry.unload("does-not-exist")


def test_unload_failure_preserves_model_and_records_error(tmp_path: Path) -> None:
    failing_adapter = SpyAdapter(fail_unload=True)
    registry = ModelRegistry(adapters={Framework.PYTORCH: failing_adapter})
    registry.register("fragile-model", tmp_path / "fragile.pt", Framework.PYTORCH)

    entry = registry.load("fragile-model")
    original_model = entry.runtime.model
    assert original_model is failing_adapter.loaded_instance

    with pytest.raises(ModelUnloadError) as exc_info:
        registry.unload("fragile-model")

    assert isinstance(exc_info.value.__cause__, RuntimeError)
    assert "adapter cleanup exploded" in str(exc_info.value)
    assert entry.runtime.status is ModelStatus.FAILED
    assert entry.runtime.error == "adapter cleanup exploded"
    assert entry.runtime.model is original_model


def test_unload_transitions_through_unloading_state(tmp_path: Path) -> None:
    observed_statuses: list[ModelStatus] = []
    registry: ModelRegistry

    def record_status(_model: Any) -> None:
        observed_statuses.append(registry.get("tracked").runtime.status)

    spy = SpyAdapter(on_unload=record_status)
    registry = ModelRegistry(adapters={Framework.PYTORCH: spy})
    registry.register("tracked", tmp_path / "tracked.pt", Framework.PYTORCH)
    registry.load("tracked")

    entry = registry.unload("tracked")

    assert observed_statuses == [ModelStatus.UNLOADING]
    assert entry.runtime.status is ModelStatus.REGISTERED
    assert entry.runtime.model is None


@pytest.mark.parametrize(
    "invalid_status",
    [ModelStatus.FAILED, ModelStatus.LOADING, ModelStatus.UNLOADING],
)
def test_unload_rejects_invalid_lifecycle_states(
    tmp_path: Path, invalid_status: ModelStatus
) -> None:
    spy = SpyAdapter()
    registry = ModelRegistry(adapters={Framework.PYTORCH: spy})
    entry = registry.register("busy-model", tmp_path / "busy.pt", Framework.PYTORCH)
    entry.runtime.status = invalid_status

    with pytest.raises(ModelUnloadError):
        registry.unload("busy-model")

    assert entry.runtime.status is invalid_status
    assert spy.unload_calls == []


def test_register_duplicate_model_id_raises(tmp_path: Path) -> None:
    registry = ModelRegistry()
    registry.register("dup-model", tmp_path / "a.pt", Framework.PYTORCH)

    with pytest.raises(ModelAlreadyRegisteredError):
        registry.register("dup-model", tmp_path / "b.pt", Framework.PYTORCH)


def test_register_normalizes_whitespace_model_id(tmp_path: Path) -> None:
    registry = ModelRegistry()
    entry = registry.register("  model1  ", tmp_path / "a.pt", Framework.PYTORCH)

    assert entry.config.model_id == "model1"
    assert registry.get("model1") is entry

    with pytest.raises(ModelAlreadyRegisteredError):
        registry.register("model1", tmp_path / "b.pt", Framework.PYTORCH)


def test_load_rejects_failed_entry_with_retained_model_and_unload_retry_recovers(
    tmp_path: Path,
) -> None:
    adapter = SpyAdapter(fail_unload=True)
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("recoverable", tmp_path / "m.pt", Framework.PYTORCH)

    entry = registry.load("recoverable")
    original_model = entry.runtime.model

    # First unload fails -> FAILED with retained model reference
    with pytest.raises(ModelUnloadError):
        registry.unload("recoverable")

    assert entry.runtime.status is ModelStatus.FAILED
    assert entry.runtime.model is original_model

    # Retrying load() must be rejected while the old model reference is still retained
    with pytest.raises(ModelLoadError):
        registry.load("recoverable")
    assert len(adapter.load_calls) == 1

    # Retrying unload() after transient failure recovers back to REGISTERED
    adapter.fail_unload = False
    recovered = registry.unload("recoverable")
    assert recovered.runtime.status is ModelStatus.REGISTERED
    assert recovered.runtime.model is None
    assert recovered.runtime.error is None


def test_load_allows_retry_after_failed_load(tmp_path: Path) -> None:
    adapter = SpyAdapter(fail_load=True)
    registry = ModelRegistry(adapters={Framework.PYTORCH: adapter})
    registry.register("retry-load", tmp_path / "m.pt", Framework.PYTORCH)

    with pytest.raises(ModelLoadError):
        registry.load("retry-load")

    entry = registry.get("retry-load")
    assert entry.status is ModelStatus.FAILED
    assert entry.runtime.model is None

    # Retrying load() succeeds when no model reference is retained
    adapter.fail_load = False
    loaded = registry.load("retry-load")
    assert loaded.status is ModelStatus.LOADED
    assert loaded.runtime.model is adapter.loaded_instance
    assert loaded.runtime.error is None


def test_unknown_model_id_raises_not_found_on_get_and_load() -> None:
    registry = ModelRegistry()

    with pytest.raises(ModelNotFoundError):
        registry.get("missing-model")

    with pytest.raises(ModelNotFoundError):
        registry.load("missing-model")


def test_failed_pytorch_load_on_missing_file_sets_failed_status(
    tmp_path: Path,
) -> None:
    registry = ModelRegistry()
    registry.register("missing-pt", tmp_path / "nope.pt", Framework.PYTORCH)

    with pytest.raises(ModelLoadError):
        registry.load("missing-pt")

    entry = registry.get("missing-pt")
    assert entry.status is ModelStatus.FAILED
    assert entry.runtime.model is None
    assert entry.runtime.error is not None
