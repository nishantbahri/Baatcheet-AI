"""Custom exception hierarchy for WRIP."""

from __future__ import annotations


class WRIPError(Exception):
    """Base class for all WRIP errors."""


class WRIPConfigError(WRIPError):
    """Raised when configuration is missing or invalid."""


class OllamaUnavailableError(WRIPError):
    """Raised when the local Ollama server cannot be reached."""


class QdrantConnectionError(WRIPError):
    """Raised when the local Qdrant store cannot be reached or opened."""


class InputTooLongError(WRIPError):
    """Raised when an embedding/generation input exceeds the model's context length."""
