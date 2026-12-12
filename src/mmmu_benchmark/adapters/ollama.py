"""Local Ollama adapter via HTTP /api/chat endpoint."""

from __future__ import annotations

import base64
import io
import os

import httpx

from mmmu_benchmark.adapters.base import BaseAdapter, ModelResponse, RetryableAPIError
from mmmu_benchmark.prompt import ImagePart, PromptPart, TextPart

RETRYABLE_HTTP_CODES = {429, 500, 502, 503, 504}


class OllamaAdapter(BaseAdapter):
    """Adapter for local Ollama multimodal models."""

    def __init__(
        self,
        model_name: str,
        host: str | None = None,
        timeout_seconds: float = 300.0,
    ) -> None:
        super().__init__(model_name)
        self.provider = "ollama"
        self.host = (host or os.getenv("OLLAMA_HOST") or "http://localhost:11434").rstrip("/")
        self.timeout_seconds = timeout_seconds

    def generate(
        self,
        prompt_parts: list[PromptPart],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        text_chunks: list[str] = []
        encoded_images: list[str] = []

        for part in prompt_parts:
            if isinstance(part, TextPart):
                text_chunks.append(part.text)
            elif isinstance(part, ImagePart):
                buf = io.BytesIO()
                img = part.image.convert("RGB") if part.image.mode != "RGB" else part.image
                img.save(buf, format="PNG")
                encoded_images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                text_chunks.append(f"<image {part.index}>")

        message: dict[str, object] = {
            "role": "user",
            "content": " ".join(text_chunks).strip(),
        }
        if encoded_images:
            message["images"] = encoded_images

        payload = {
            "model": self.model_name,
            "messages": [message],
            "stream": False,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens,
            },
        }

        try:
            resp = httpx.post(
                f"{self.host}/api/chat",
                json=payload,
                timeout=self.timeout_seconds,
            )
        except (httpx.TimeoutException, httpx.ConnectError, httpx.NetworkError) as exc:
            raise RetryableAPIError(f"Ollama connection/timeout error: {exc}") from exc

        if resp.status_code in RETRYABLE_HTTP_CODES:
            raise RetryableAPIError(f"Ollama HTTP {resp.status_code}: {resp.text}")
        resp.raise_for_status()

        data = resp.json()
        msg = data.get("message", {})
        content = msg.get("content", "") or ""
        thinking = msg.get("thinking", "") or ""
        full_text = f"<think>{thinking}</think>\n{content}" if thinking else content
        return ModelResponse(
            text=full_text,
            input_tokens=int(data.get("prompt_eval_count", 0) or 0),
            output_tokens=int(data.get("eval_count", 0) or 0),
        )
