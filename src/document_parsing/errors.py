class MissingInputError(FileNotFoundError):
    """Raised when a required source asset is unavailable."""


class ExtractionError(ValueError):
    """A fine extractor failed on one component's data.

    Safe mode records it and continues.
    """


class ProviderError(RuntimeError):
    """An external provider failed after retries; safe mode records it and continues."""
