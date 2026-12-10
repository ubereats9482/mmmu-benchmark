"""Tests for the lazy Hugging Face Transformers provider."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from PIL import Image

from mmmu_benchmark import cli
from mmmu_benchmark.adapters import TransformersAdapter
from mmmu_benchmark.cli import build_adapter, parse_args
from mmmu_benchmark.dataset import MMMUItem
from mmmu_benchmark.prompt import ImagePart, TextPart
from mmmu_benchmark.runner import run_evaluation


class FakeTensor:
    def __init__(self, values: list[list[int]]) -> None:
        self.values = values
        self.shape = (len(values), len(values[0]) if values else 0)

    def __getitem__(self, key: tuple[slice, slice]) -> FakeTensor:
        rows, columns = key
        return FakeTensor([row[columns] for row in self.values[rows]])


class FakeBatch(dict[str, Any]):
    def to(self, device: str) -> FakeBatch:
        self.device = device
        return self


class FakeProcessor:
    def __init__(self) -> None:
        self.messages: list[dict[str, Any]] | None = None
        self.decoded_ids: FakeTensor | None = None

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> FakeBatch:
        self.messages = messages
        return FakeBatch(input_ids=FakeTensor([[1, 2, 3]]))

    def batch_decode(self, token_ids: FakeTensor, *, skip_special_tokens: bool) -> list[str]:
        self.decoded_ids = token_ids
        assert skip_special_tokens is True
        return ["Answer: B"]


class FakeModel:
    device = "cpu"

    def __init__(self) -> None:
        self.generation_args: dict[str, Any] | None = None

    def generate(self, **kwargs: Any) -> FakeTensor:
        self.generation_args = kwargs
        return FakeTensor([[1, 2, 3, 10, 11]])


def _install_fake_transformers(
    monkeypatch: Any, model: FakeModel, processor: FakeProcessor
) -> dict[str, list[tuple[str, dict[str, Any]]]]:
    calls: dict[str, list[tuple[str, dict[str, Any]]]] = {"model": [], "processor": []}

    class FakeLoader:
        @classmethod
        def from_pretrained(cls, model_name: str, **kwargs: Any) -> Any:
            kind = "model" if cls is FakeModelLoader else "processor"
            calls[kind].append((model_name, kwargs))
            return model if kind == "model" else processor

    class FakeModelLoader(FakeLoader):
        pass

    class FakeProcessorLoader(FakeLoader):
        pass

    transformers_module = ModuleType("transformers")
    transformers_module.AutoModelForMultimodalLM = FakeModelLoader  # type: ignore[attr-defined]
    transformers_module.AutoProcessor = FakeProcessorLoader  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers_module)
    return calls


def test_transformers_adapter_keeps_interleaved_images_and_uses_shared_decoding(
    monkeypatch: Any,
) -> None:
    processor = FakeProcessor()
    model = FakeModel()
    calls = _install_fake_transformers(monkeypatch, model, processor)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")
    image_1 = Image.new("RGB", (4, 4), "red")
    image_2 = Image.new("RGB", (4, 4), "blue")

    response = adapter.generate(
        [
            TextPart("Compare "),
            ImagePart(1, image_1),
            TextPart(" with "),
            ImagePart(2, image_2),
            TextPart("."),
        ],
        temperature=0.0,
        top_p=1.0,
        max_tokens=128,
    )

    assert response.text == "Answer: B"
    assert response.input_tokens == 3
    assert response.output_tokens == 2
    assert [part["type"] for part in processor.messages[0]["content"]] == [
        "text",
        "image",
        "text",
        "image",
        "text",
    ]
    assert processor.messages[0]["content"][1]["image"] is image_1
    assert processor.messages[0]["content"][3]["image"] is image_2
    assert model.generation_args is not None
    assert model.generation_args["max_new_tokens"] == 128
    assert model.generation_args["do_sample"] is False
    assert model.generation_args["input_ids"].shape == (1, 3)
    assert calls["processor"] == [("meta-models/Muse-Glimmer-30B", {})]
    assert calls["model"] == [
        (
            "meta-models/Muse-Glimmer-30B",
            {"dtype": "auto", "device_map": "auto"},
        )
    ]


def test_transformers_provider_is_lazy_for_dry_run(
    monkeypatch: Any, capsys: Any
) -> None:
    monkeypatch.delitem(sys.modules, "transformers", raising=False)
    monkeypatch.setattr(cli, "load_mmmu_dataset", lambda **_: [])

    exit_code = cli.main(
        [
            "--provider",
            "transformers",
            "--model",
            "meta-models/Muse-Glimmer-30B",
            "--smoke-test",
            "--limit",
            "5",
            "--dry-run",
        ]
    )
    summary = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert summary["dry_run"] is True
    assert summary["cost_estimate"]["total_items"] == 0


def test_transformers_provider_uses_runner_parsing_and_persistence(
    monkeypatch: Any, tmp_path: Path
) -> None:
    processor = FakeProcessor()
    model = FakeModel()
    _install_fake_transformers(monkeypatch, model, processor)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")
    item = MMMUItem(
        id="transformers_q1",
        subject="Math",
        discipline="Science",
        question_type="multiple-choice",
        question="Which answer is correct?",
        options=["First", "Second"],
        answer="B",
        images=[],
    )

    summary = run_evaluation(
        [item],
        adapter,
        output_dir=tmp_path,
        strict_parsing=True,
    )
    saved_records = [
        json.loads(line)
        for line in Path(summary["results_jsonl"])
        .read_text(encoding="utf-8")
        .splitlines()
    ]

    assert summary["metrics"]["overall"]["n_total"] == 1
    assert summary["metrics"]["overall"]["n_correct"] == 1
    assert saved_records[0]["raw_response"] == "Answer: B"
    assert saved_records[0]["status"] == "success"
    assert saved_records[0]["strict_parsing"] is True
    assert model.generation_args is not None
    assert model.generation_args["max_new_tokens"] == 2048
    assert model.generation_args["do_sample"] is False


def test_cli_accepts_transformers_provider() -> None:
    args = parse_args(["--provider", "transformers", "--model", "local-model"])

    assert args.provider == "transformers"
    assert isinstance(build_adapter(args.provider, args.model), TransformersAdapter)
