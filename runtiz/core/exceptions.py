class RuntizError(Exception):
    """Base exception for Runtiz."""


class ModelNotFoundError(RuntizError):
    """Raised when a requested model does not exist."""


class ModelAlreadyRegisteredError(RuntizError):
    """Raised when attempting to register a model ID that already exists."""


class ModelLoadError(RuntizError):
    """Raised when a model cannot be loaded."""


class ModelUnloadError(RuntizError):
    """Raised when a model cannot be unloaded."""


class InferenceError(RuntizError):
    """Raised when model execution fails."""
