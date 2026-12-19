from pathlib import Path
from typing import Any

from runtiz.core.exceptions import (
    InferenceError,
    ModelAlreadyRegisteredError,
    ModelLoadError,
    ModelNotFoundError,
    ModelUnloadError,
    RuntizError,
)
from runtiz.registry.adapters import BaseModelAdapter, PyTorchAdapter, SklearnAdapter
from runtiz.registry.model_entry import (
    Framework,
    ModelConfig,
    ModelEntry,
    ModelRuntimeState,
    ModelStatus,
)


class ModelRegistry:
    """Central manager for model registration, lookup, loading, and unloading."""

    def __init__(
        self,
        adapters: dict[Framework, BaseModelAdapter] | None = None,
    ) -> None:
        self._entries: dict[str, ModelEntry] = {}
        self._adapters: dict[Framework, BaseModelAdapter] = (
            dict(adapters)
            if adapters is not None
            else {
                Framework.PYTORCH: PyTorchAdapter(),
                Framework.SKLEARN: SklearnAdapter(),
            }
        )

    def register(
        self,
        model_id: str,
        path: str | Path,
        framework: Framework | str,
    ) -> ModelEntry:
        """Register a new model without loading it into memory."""
        if not model_id or not model_id.strip():
            raise ValueError("model_id must be a non-empty string.")
        model_id = model_id.strip()
        if model_id in self._entries:
            raise ModelAlreadyRegisteredError(
                f"Model '{model_id}' is already registered."
            )

        try:
            framework_enum = (
                framework if isinstance(framework, Framework) else Framework(framework)
            )
        except ValueError as exc:
            raise ValueError(f"Unsupported framework: {framework!r}") from exc

        if framework_enum not in self._adapters:
            raise ValueError(
                f"No adapter configured for framework '{framework_enum.value}'."
            )

        config = ModelConfig(
            model_id=model_id,
            path=Path(path),
            framework=framework_enum,
        )
        entry = ModelEntry(config=config, runtime=ModelRuntimeState())
        self._entries[model_id] = entry
        return entry

    def get(self, model_id: str) -> ModelEntry:
        """Retrieve a registered model entry by ID."""
        try:
            return self._entries[model_id]
        except KeyError as exc:
            raise ModelNotFoundError(
                f"Model '{model_id}' is not registered."
            ) from exc

    def list_models(self) -> list[ModelEntry]:
        """Return all registered model entries."""
        return list(self._entries.values())

    def _get_adapter(
        self,
        framework: Framework,
        error_cls: type[RuntizError] = RuntizError,
    ) -> BaseModelAdapter:
        """Select the adapter corresponding to the given framework."""
        try:
            return self._adapters[framework]
        except KeyError as exc:
            raise error_cls(
                f"No adapter configured for framework '{framework.value}'."
            ) from exc

    def load(self, model_id: str) -> ModelEntry:
        """Load a registered model into memory using its framework adapter."""
        entry = self.get(model_id)

        if entry.status is ModelStatus.LOADED:
            return entry
        if entry.status in (ModelStatus.LOADING, ModelStatus.UNLOADING):
            raise ModelLoadError(
                f"Cannot load model '{model_id}' while in state '{entry.status.value}'."
            )
        if entry.status is ModelStatus.FAILED and entry.runtime.model is not None:
            raise ModelLoadError(
                f"Cannot reload model '{model_id}': previous unload failed and a model reference is still retained."
            )

        adapter = self._get_adapter(entry.config.framework, error_cls=ModelLoadError)

        entry.mark_loading()
        try:
            model = adapter.load(entry.config.path)
        except ModelLoadError as exc:
            entry.mark_failed(str(exc), clear_model=True)
            raise
        except Exception as exc:
            entry.mark_failed(str(exc), clear_model=True)
            raise ModelLoadError(
                f"Failed to load model '{model_id}': {exc}"
            ) from exc

        entry.mark_loaded(model)
        return entry

    def unload(self, model_id: str) -> ModelEntry:
        """Unload a loaded model and release its in-memory reference."""
        entry = self.get(model_id)

        if entry.status is ModelStatus.REGISTERED:
            return entry
        if entry.status is ModelStatus.FAILED and entry.runtime.model is None:
            raise ModelUnloadError(
                f"Cannot unload model '{model_id}': model is in FAILED state with no loaded instance."
            )
        if entry.status in (ModelStatus.LOADING, ModelStatus.UNLOADING):
            raise ModelUnloadError(
                f"Cannot unload model '{model_id}' while in state '{entry.status.value}'."
            )

        adapter = self._get_adapter(entry.config.framework, error_cls=ModelUnloadError)
        entry.mark_unloading()

        try:
            adapter.unload(entry.runtime.model)
        except Exception as exc:
            entry.mark_failed(str(exc), clear_model=False)
            raise ModelUnloadError(
                f"Failed to unload model '{model_id}': {exc}"
            ) from exc

        entry.mark_unloaded()
        return entry

    def predict(self, model_id: str, inputs: Any) -> Any:
        """Execute inference using a registered and loaded model."""
        entry = self.get(model_id)

        if entry.status is not ModelStatus.LOADED or entry.runtime.model is None:
            raise InferenceError(
                f"Cannot run inference on model '{model_id}': model is in state '{entry.status.value}'."
            )

        adapter = self._get_adapter(entry.config.framework, error_cls=InferenceError)
        return adapter.predict(entry.runtime.model, inputs)
