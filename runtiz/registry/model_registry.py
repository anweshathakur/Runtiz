from pathlib import Path

from runtiz.core.exceptions import (
    ModelAlreadyRegisteredError,
    ModelLoadError,
    ModelNotFoundError,
    ModelUnloadError,
)
from runtiz.registry.adapters import BaseModelAdapter, PyTorchAdapter, SklearnAdapter
from runtiz.registry.model_entry import Framework, ModelConfig, ModelEntry, ModelStatus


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
        entry = ModelEntry(config=config)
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

    def _get_adapter(self, framework: Framework) -> BaseModelAdapter:
        """Select the adapter corresponding to the given framework."""
        try:
            return self._adapters[framework]
        except KeyError as exc:
            raise ModelUnloadError(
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

        try:
            adapter = self._adapters[entry.config.framework]
        except KeyError as exc:
            raise ModelLoadError(
                f"No adapter configured for framework '{entry.config.framework.value}'."
            ) from exc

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
        if entry.status is ModelStatus.FAILED:
            raise ModelUnloadError(
                f"Cannot unload model '{model_id}': model is in FAILED state."
            )
        if entry.status in (ModelStatus.LOADING, ModelStatus.UNLOADING):
            raise ModelUnloadError(
                f"Cannot unload model '{model_id}' while in state '{entry.status.value}'."
            )

        adapter = self._get_adapter(entry.config.framework)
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
