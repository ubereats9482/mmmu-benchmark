"""Local Hugging Face Transformers adapter for multimodal models."""

from __future__ import annotations

import errno
import re
import socket
from typing import Any

import httpx

from mmmu_benchmark.adapters.base import BaseAdapter, ModelResponse, RetryableAPIError
from mmmu_benchmark.prompt import ImagePart, PromptPart, TextPart

RETRYABLE_HUB_HTTP_CODES = {429, 500, 502, 503, 504}
MUSE_ASSISTANT_MESSAGE_RE = re.compile(
    r"(?:<\|start\|>assistant)?(?:\s+to=([^\s<]+))?<\|message\|>"
    r"(.*?)(?:<\|eom\|>|<\|eot\|>|<\|ghissue\|>|$)",
    re.DOTALL,
)


def _is_transient_checkpoint_error(exc: Exception, hub_error_type: type[Exception]) -> bool:
    if isinstance(
        exc,
        (httpx.TimeoutException, httpx.NetworkError, TimeoutError, ConnectionError),
    ):
        return True
    if isinstance(exc, (httpx.HTTPStatusError, hub_error_type)):
        response = getattr(exc, "response", None)
        if response is not None:
            return response.status_code in RETRYABLE_HUB_HTTP_CODES
    if isinstance(exc, OSError):
        transient_errnos = {
            errno.ECONNABORTED,
            errno.ECONNREFUSED,
            errno.ECONNRESET,
            errno.EHOSTUNREACH,
            errno.ENETDOWN,
            errno.ENETUNREACH,
            errno.EPIPE,
            errno.ETIMEDOUT,
        }
        if exc.errno in transient_errnos:
            return True
        if isinstance(exc, socket.gaierror) and exc.errno == socket.EAI_AGAIN:
            return True
    cause = exc.__cause__ or exc.__context__
    return cause is not None and _is_transient_checkpoint_error(cause, hub_error_type)


def _normalize_muse_response(text: str) -> str:
    """Keep Muse's final user-channel answer distinct from internal reasoning."""
    messages = MUSE_ASSISTANT_MESSAGE_RE.findall(text)
    if not messages:
        return text

    reasoning = [content.strip() for recipient, content in messages if recipient == "self"]
    final = [
        content.strip()
        for recipient, content in messages
        if recipient in (None, "", "user")
    ]
    if final:
        answer = "\n".join(final).strip()
        if reasoning:
            return f"<think>{' '.join(reasoning)}</think>\n{answer}"
        return answer
    if reasoning:
        return f"<think>{' '.join(reasoning)}</think>"
    return ""


class TransformersAdapter(BaseAdapter):
    """Run image-text-to-text models through the Transformers API."""

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        self._model: Any | None = None
        self._processor: Any | None = None

    @property
    def result_key(self) -> str:
        return f"transformers:{self.model_name}"

    def _load_model(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        try:
            from huggingface_hub.errors import HfHubHTTPError
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "The Transformers provider requires PyTorch and Transformers >=5.15.0. "
                "Install them with `pip install 'mmmu-benchmark[transformers]'`."
            ) from exc

        try:
            self._processor = AutoProcessor.from_pretrained(self.model_name)
            self._model = AutoModelForMultimodalLM.from_pretrained(
                self.model_name,
                dtype="auto",
                device_map="auto",
            )
        except (OSError, httpx.HTTPError, HfHubHTTPError) as exc:
            if _is_transient_checkpoint_error(exc, HfHubHTTPError):
                raise RetryableAPIError(f"Transient Hugging Face loading error: {exc}") from exc
            raise

    def generate(
        self,
        prompt_parts: list[PromptPart],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        self._load_model()
        assert self._model is not None
        assert self._processor is not None

        content: list[dict[str, Any]] = []
        for part in prompt_parts:
            if isinstance(part, TextPart):
                content.append({"type": "text", "text": part.text})
            elif isinstance(part, ImagePart):
                content.append({"type": "image", "image": part.image})

        inputs = self._processor.apply_chat_template(
            [{"role": "user", "content": content}],
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",
        ).to(self._model.device)
        input_length = inputs["input_ids"].shape[-1]

        generation_args: dict[str, Any] = {
            "max_new_tokens": max_tokens,
            "do_sample": temperature > 0,
        }
        if temperature > 0:
            generation_args["temperature"] = temperature
            generation_args["top_p"] = top_p

        generated_ids = self._model.generate(**inputs, **generation_args)
        output_ids = generated_ids[:, input_length:]
        decoded = self._processor.batch_decode(output_ids, skip_special_tokens=False)[0]
        text = _normalize_muse_response(decoded)
        return ModelResponse(
            text=text,
            input_tokens=input_length,
            output_tokens=output_ids.shape[-1],
            raw_text=decoded,
        )
