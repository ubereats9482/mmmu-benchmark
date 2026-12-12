"""Local Hugging Face Transformers adapter for multimodal models."""

from __future__ import annotations

import errno
import re
import socket
from typing import Any

import httpx

from mmmu_benchmark.adapters.base import (
    BaseAdapter,
    ModelResponse,
    RetryableAPIError,
    RunWideInitializationError,
)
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


def _extract_muse_final_response(text: str) -> str | None:
    """Return only Muse's user-channel content, excluding reasoning and tool calls."""
    messages = MUSE_ASSISTANT_MESSAGE_RE.findall(text)
    if not messages:
        return None

    final = [
        content.strip()
        for recipient, content in messages
        if recipient in (None, "", "user")
    ]
    return "\n".join(final).strip()


class TransformersAdapter(BaseAdapter):
    """Run image-text-to-text models through the Transformers API."""

    def __init__(self, model_name: str, revision: str = "main") -> None:
        super().__init__(model_name)
        self.provider = "transformers"
        self.revision = revision
        self._resolved_revision: str | None = None
        self._model: Any | None = None
        self._processor: Any | None = None
        self._initialization_error: Exception | None = None

    @property
    def result_key(self) -> str:
        return self.model_name

    @property
    def checkpoint_revision(self) -> str:
        if self._resolved_revision is not None:
            return self._resolved_revision
        if self._model is not None:
            config = getattr(self._model, "config", None)
            commit_hash = getattr(config, "_commit_hash", None)
            if commit_hash:
                resolved = str(commit_hash)
                self._resolved_revision = resolved
                return resolved
        return self.revision

    def resolve_checkpoint_identity(self) -> str:
        """Resolve a stable commit identity without loading model weights."""
        if len(self.revision) >= 7 and re.fullmatch(r"[0-9a-fA-F]+", self.revision):
            resolved = self.revision
            self._resolved_revision = resolved
            return resolved
        if self._model is not None:
            return self.checkpoint_revision
        try:
            from huggingface_hub import HfApi

            info = HfApi().model_info(
                repo_id=self.model_name,
                revision=self.revision,
                timeout=10.0,
            )
            commit_hash = getattr(info, "sha", None)
            if commit_hash:
                resolved = str(commit_hash)
                self._resolved_revision = resolved
                return resolved
        except Exception as metadata_exc:
            try:
                self._load_model()
                resolved = self.checkpoint_revision
                if resolved != self.revision:
                    return resolved
            except RetryableAPIError:
                raise
            except Exception as load_exc:
                raise RunWideInitializationError(
                    "Cannot resolve Transformers checkpoint identity "
                    f"for {self.model_name}: {metadata_exc}"
                ) from load_exc
        raise RunWideInitializationError(
            "Cannot resolve Transformers checkpoint identity "
            f"for {self.model_name}"
        )

    def _load_model(self) -> None:
        if self._model is not None and self._processor is not None:
            return
        if self._initialization_error is not None:
            raise RunWideInitializationError(
                str(self._initialization_error)
            ) from self._initialization_error

        try:
            from huggingface_hub.errors import HfHubHTTPError
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            init_error = (
                "The Transformers provider requires PyTorch and Transformers >=5.15.0. "
                "Install them with `pip install 'mmmu-benchmark[transformers]'`."
            )
            self._initialization_error = ImportError(init_error)
            raise RunWideInitializationError(init_error) from exc

        try:
            load_kwargs = {} if self.revision == "main" else {"revision": self.revision}
            self._processor = AutoProcessor.from_pretrained(self.model_name, **load_kwargs)
            self._model = AutoModelForMultimodalLM.from_pretrained(
                self.model_name,
                dtype="auto",
                device_map="auto",
                **load_kwargs,
            )
        except Exception as exc:
            if _is_transient_checkpoint_error(exc, HfHubHTTPError):
                raise RetryableAPIError(f"Transient Hugging Face loading error: {exc}") from exc
            self._initialization_error = exc
            raise RunWideInitializationError(
                f"Transformers initialization failed for {self.model_name}: {exc}"
            ) from exc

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
        text = _extract_muse_final_response(decoded)
        if text is None:
            text = self._processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return ModelResponse(
            text=text,
            input_tokens=input_length,
            output_tokens=output_ids.shape[-1],
            raw_text=decoded,
        )
