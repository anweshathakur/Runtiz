class RuntizError(Exception):
    """Base exception for Runtiz."""


class ModelNotFoundError(RuntizError):
    """Raised when a requested model does not exist."""


class ModelLoadError(RuntizError):
    """Raised when a model cannot be loaded."""


class InferenceError(RuntizError):
    """Raised when model execution fails."""
