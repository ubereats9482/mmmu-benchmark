"""Base model adapter interface and shared error types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from mmmu_benchmark.prompt import PromptPart


class RetryableAPIError(Exception):
    """Raised when an API error is transient and eligible for exponential backoff retry."""


class GeminiSafetyError(Exception):
    """Raised when Gemini refuses a request due to prompt or candidate safety blocking."""


class RunWideInitializationError(Exception):
    """Raised when a provider cannot initialize and every item would fail the same way."""


@dataclass
class ModelResponse:
    """Normalized model generation output."""

    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw_text: str | None = None


class BaseAdapter(ABC):
    """Abstract base class for MLLM adapters."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self.provider = "unknown"

    @property
    def result_key(self) -> str:
        """Return the model identity used to isolate persisted evaluation results."""
        return self.model_name

    def resolve_checkpoint_identity(self) -> str | None:
        """Resolve the stable checkpoint identity used for reuse and attribution."""
        return getattr(self, "checkpoint_revision", None)

    @abstractmethod
    def generate(
        self,
        prompt_parts: list[PromptPart],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        """Generate a response given interleaved prompt parts."""
