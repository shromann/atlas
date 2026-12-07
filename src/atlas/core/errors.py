"""Core exceptions for the Atlas research platform."""

from __future__ import annotations


class AtlasError(Exception):
    """Base exception for all Atlas errors."""

    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        details: dict | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.code = code
        self.details = details or {}

    def __str__(self) -> str:  # pragma: no cover - trivial
        if self.code:
            return f"[{self.code}] {self.message}"
        return self.message


class ConfigurationError(AtlasError):
    """Raised when configuration is invalid or missing."""


class ProviderError(AtlasError):
    """Raised when a data provider fails."""


class ProviderAuthenticationError(ProviderError):
    """Raised when provider authentication fails."""


class ProviderRateLimitedError(ProviderError):
    """Raised when a provider rate limit is hit."""


class ProviderNotAvailableError(ProviderError):
    """Raised when a provider is not available or not configured."""


class DataError(AtlasError):
    """Raised when data is invalid or missing."""


class ExperimentError(AtlasError):
    """Raised when an experiment cannot be executed."""


class HypothesisError(AtlasError):
    """Raised when a hypothesis is invalid."""


class StorageError(AtlasError):
    """Raised when the research store fails."""


class LookAheadBiasError(AtlasError):
    """Raised when an operation would introduce look-ahead bias."""
