"""Google Gemini / Gemma API adapter using google-genai SDK."""

from __future__ import annotations

import os
from typing import Any

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError

from mmmu_benchmark.adapters.base import (
    BaseAdapter,
    GeminiSafetyError,
    ModelResponse,
    RetryableAPIError,
)
from mmmu_benchmark.prompt import ImagePart, PromptPart, TextPart

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}
DEFAULT_TIMEOUT_MS = 120_000


class GeminiAdapter(BaseAdapter):
    """Adapter for Gemini and Gemma models via Gemini Developer API."""

    def __init__(
        self,
        model_name: str,
        api_key: str | None = None,
        timeout_ms: int = DEFAULT_TIMEOUT_MS,
    ) -> None:
        super().__init__(model_name)
        self.provider = "gemini"
        key = api_key or os.getenv("GEMINI_API_KEY")
        if not key:
            raise ValueError("GEMINI_API_KEY is required for GeminiAdapter.")
        self.client = genai.Client(
            api_key=key,
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

    def generate(
        self,
        prompt_parts: list[PromptPart],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        contents: list[Any] = []
        for part in prompt_parts:
            if isinstance(part, TextPart):
                contents.append(part.text)
            elif isinstance(part, ImagePart):
                contents.append(part.image)

        config = types.GenerateContentConfig(
            temperature=temperature,
            top_p=top_p,
            max_output_tokens=max_tokens,
        )

        try:
            response = self.client.models.generate_content(
                model=self.model_name,
                contents=contents,
                config=config,
            )
        except APIError as exc:
            code = getattr(exc, "code", None)
            if code in RETRYABLE_HTTP_CODES:
                raise RetryableAPIError(f"Gemini API error {code}: {exc}") from exc
            raise
        except (TimeoutError, ConnectionError, OSError, httpx.TransportError) as exc:
            raise RetryableAPIError(f"Network error calling Gemini API: {exc}") from exc

        prompt_feedback = getattr(response, "prompt_feedback", None)
        block_reason = getattr(prompt_feedback, "block_reason", None)
        if block_reason is not None:
            reason_name = getattr(block_reason, "name", str(block_reason))
            if str(reason_name).upper() not in {"NONE", "BLOCK_REASON_UNSPECIFIED"}:
                raise GeminiSafetyError(
                    f"Gemini blocked the prompt by safety policy: {reason_name}"
                )

        thoughts: list[str] = []
        answers: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        candidate = candidates[0] if candidates else None
        finish_reason = getattr(candidate, "finish_reason", None) if candidate else None
        finish_name = getattr(finish_reason, "name", str(finish_reason or ""))
        finish_upper = str(finish_name).upper()
        safety_reason_markers = (
            "SAFETY",
            "BLOCKLIST",
            "PROHIBITED",
            "SPII",
            "RECITATION",
            "MODEL_ARMOR",
            "IMAGE_SAFETY",
            "IMAGE_PROHIBITED",
            "IMAGE_RECITATION",
        )
        if any(marker in finish_upper for marker in safety_reason_markers):
            raise GeminiSafetyError(
                f"Gemini blocked candidate generation by safety policy: {finish_name}"
            )

        if candidate and getattr(candidate, "content", None):
            for part in getattr(candidate.content, "parts", None) or []:
                part_text = getattr(part, "text", None) or ""
                if not part_text:
                    continue
                if getattr(part, "thought", False):
                    thoughts.append(part_text)
                else:
                    answers.append(part_text)

        try:
            response_text = response.text
        except (AttributeError, ValueError):
            response_text = None
        answer_text = "".join(answers) if answers else (response_text or "")
        if thoughts:
            text = f"<think>{''.join(thoughts)}</think>\n{answer_text}".strip()
        else:
            text = answer_text

        usage = getattr(response, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        candidates_tok = getattr(usage, "candidates_token_count", 0) or 0
        thoughts_tok = getattr(usage, "thoughts_token_count", 0) or 0
        out_tok = candidates_tok + thoughts_tok
        if "MAX_TOKENS" in finish_upper and out_tok < max_tokens:
            out_tok = max_tokens
        return ModelResponse(
            text=text,
            input_tokens=in_tok,
            output_tokens=out_tok,
            raw_text=text,
        )
