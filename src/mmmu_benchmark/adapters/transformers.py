"""Local Hugging Face Transformers adapter for multimodal models."""

from __future__ import annotations

from typing import Any

from mmmu_benchmark.adapters.base import BaseAdapter, ModelResponse
from mmmu_benchmark.prompt import ImagePart, PromptPart, TextPart


class TransformersAdapter(BaseAdapter):
    """Run image-text-to-text models through the Transformers API."""

    def __init__(self, model_name: str) -> None:
        super().__init__(model_name)
        self._model: Any | None = None
        self._processor: Any | None = None

    def _load_model(self) -> None:
        if self._model is not None and self._processor is not None:
            return

        try:
            from transformers import AutoModelForMultimodalLM, AutoProcessor
        except ImportError as exc:
            raise ImportError(
                "The Transformers provider requires PyTorch and Transformers >=5.15.0. "
                "Install them with `pip install 'mmmu-benchmark[transformers]'`."
            ) from exc

        self._processor = AutoProcessor.from_pretrained(self.model_name)
        self._model = AutoModelForMultimodalLM.from_pretrained(
            self.model_name,
            dtype="auto",
            device_map="auto",
        )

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
        text = self._processor.batch_decode(output_ids, skip_special_tokens=True)[0]
        return ModelResponse(
            text=text,
            input_tokens=input_length,
            output_tokens=output_ids.shape[-1],
        )
