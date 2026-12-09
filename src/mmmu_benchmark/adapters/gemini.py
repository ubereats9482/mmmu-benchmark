"""Google Gemini / Gemma API adapter using google-genai SDK."""

from __future__ import annotations

import os
from typing import Any

import httpx
from google import genai
from google.genai import types
from google.genai.errors import APIError

from mmmu_benchmark.adapters.base import BaseAdapter, ModelResponse, RetryableAPIError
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

        thoughts: list[str] = []
        answers: list[str] = []
        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            for part in getattr(candidates[0].content, "parts", None) or []:
                part_text = getattr(part, "text", None) or ""
                if not part_text:
                    continue
                if getattr(part, "thought", False):
                    thoughts.append(part_text)
                else:
                    answers.append(part_text)

        answer_text = "".join(answers) if answers else (response.text or "")
        if thoughts:
            text = f"<think>{''.join(thoughts)}</think>\n{answer_text}".strip()
        else:
            text = answer_text

        usage = getattr(response, "usage_metadata", None)
        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        out_tok = getattr(usage, "candidates_token_count", 0) or 0
        return ModelResponse(text=text, input_tokens=in_tok, output_tokens=out_tok)
