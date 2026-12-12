"""Tests for the lazy Hugging Face Transformers provider."""

from __future__ import annotations

import errno
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

from PIL import Image

from mmmu_benchmark import cli
from mmmu_benchmark.adapters import TransformersAdapter
from mmmu_benchmark.adapters.base import RunWideInitializationError
from mmmu_benchmark.cli import build_adapter, parse_args
from mmmu_benchmark.dataset import MMMUItem
from mmmu_benchmark.prompt import ImagePart, TextPart
from mmmu_benchmark.runner import run_evaluation, sanitize_model_name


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
    def __init__(
        self,
        decoded_text: str | None = None,
        plain_text: str = "Answer: B",
    ) -> None:
        self.messages: list[dict[str, Any]] | None = None
        self.decoded_ids: FakeTensor | None = None
        self.decoded_text = decoded_text or (
            " to=self<|message|>considering (A)<|eom|>"
            "<|start|>assistant to=user<|message|>Answer: B<|eot|>"
        )
        self.plain_text = plain_text
        self.decode_options: list[bool] = []

    def apply_chat_template(self, messages: list[dict[str, Any]], **kwargs: Any) -> FakeBatch:
        self.messages = messages
        return FakeBatch(input_ids=FakeTensor([[1, 2, 3]]))

    def batch_decode(self, token_ids: FakeTensor, *, skip_special_tokens: bool) -> list[str]:
        self.decoded_ids = token_ids
        self.decode_options.append(skip_special_tokens)
        return [self.plain_text if skip_special_tokens else self.decoded_text]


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
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "model_info",
        lambda *args, **kwargs: SimpleNamespace(sha="resolved-commit"),
    )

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
    assert processor.decode_options == [False]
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
    assert saved_records[0]["raw_response"] == (
        " to=self<|message|>considering (A)<|eom|>"
        "<|start|>assistant to=user<|message|>Answer: B<|eot|>"
    )
    assert saved_records[0]["normalized_response"] == "Answer: B"
    assert saved_records[0]["status"] == "success"
    assert saved_records[0]["strict_parsing"] is True
    assert model.generation_args is not None
    assert model.generation_args["max_new_tokens"] == 2048
    assert model.generation_args["do_sample"] is False
    assert processor.decode_options == [False]


def test_muse_reasoning_channel_is_not_treated_as_final_answer(
    monkeypatch: Any, tmp_path: Path
) -> None:
    processor = FakeProcessor(
        " to=self<|message|>Answer: B<|eot|>"
    )
    model = FakeModel()
    _install_fake_transformers(monkeypatch, model, processor)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")
    item = MMMUItem(
        id="reasoning_only",
        subject="Math",
        discipline="Science",
        question_type="multiple-choice",
        question="Which answer is correct?",
        options=["First", "Second"],
        answer="B",
        images=[],
    )

    summary = run_evaluation([item], adapter, output_dir=tmp_path, strict_parsing=True)
    saved_records = [
        json.loads(line)
        for line in Path(summary["results_jsonl"]).read_text(encoding="utf-8").splitlines()
    ]

    assert summary["metrics"]["overall"]["n_correct"] == 0
    assert summary["metrics"]["overall"]["parse_failure_count"] == 1
    assert saved_records[0]["raw_response"] == (
        " to=self<|message|>Answer: B<|eot|>"
    )
    assert saved_records[0]["normalized_response"] == ""

    resumed_summary = run_evaluation(
        [item],
        adapter,
        output_dir=tmp_path,
        strict_parsing=True,
        resume=True,
    )
    assert resumed_summary["metrics"]["overall"]["n_correct"] == 0


def test_transient_checkpoint_loading_error_uses_runner_retry(
    monkeypatch: Any, tmp_path: Path
) -> None:
    processor = FakeProcessor()
    model = FakeModel()
    calls = _install_fake_transformers(monkeypatch, model, processor)
    original_loader = sys.modules["transformers"].AutoProcessor.from_pretrained
    failures_remaining = 1

    def flaky_loader(
        cls: type, model_name: str, **kwargs: Any
    ) -> FakeProcessor:
        nonlocal failures_remaining
        if failures_remaining:
            failures_remaining -= 1
            raise OSError(errno.EHOSTUNREACH, "temporary connection failure")
        return original_loader(model_name, **kwargs)

    sys.modules["transformers"].AutoProcessor.from_pretrained = classmethod(flaky_loader)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")
    item = MMMUItem(
        id="retry_checkpoint",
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
        sleep_fn=lambda _: None,
    )

    assert summary["metrics"]["overall"]["n_correct"] == 1
    record = json.loads(Path(summary["results_jsonl"]).read_text(encoding="utf-8"))
    assert record["attempts"] == 2
    assert len(calls["processor"]) == 1


def test_non_transient_checkpoint_loading_error_is_not_retryable(
    monkeypatch: Any,
) -> None:
    processor = FakeProcessor()
    model = FakeModel()
    _install_fake_transformers(monkeypatch, model, processor)

    def broken_loader(cls: type, model_name: str, **kwargs: Any) -> FakeProcessor:
        raise OSError("invalid processor configuration")

    sys.modules["transformers"].AutoProcessor.from_pretrained = classmethod(broken_loader)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")

    error: Exception | None = None
    try:
        adapter.generate([])
    except RunWideInitializationError as exc:
        error = exc

    assert error is not None
    assert "invalid processor configuration" in str(error)


def test_checkpoint_identity_outage_fails_before_inference(monkeypatch: Any) -> None:
    import huggingface_hub

    processor = FakeProcessor()
    model = FakeModel()
    _install_fake_transformers(monkeypatch, model, processor)
    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "model_info",
        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("hub unavailable")),
    )

    def broken_loader(cls: type, model_name: str, **kwargs: Any) -> FakeProcessor:
        raise OSError("invalid processor configuration")

    sys.modules["transformers"].AutoProcessor.from_pretrained = classmethod(broken_loader)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")

    try:
        adapter.resolve_checkpoint_identity()
    except RunWideInitializationError as exc:
        assert "Cannot resolve Transformers checkpoint identity" in str(exc)
    else:
        raise AssertionError("Metadata and model resolution failure must stop the run")


def test_non_muse_models_skip_special_tokens_in_scoring_text(
    monkeypatch: Any,
) -> None:
    processor = FakeProcessor("x<|im_end|>", plain_text="x")
    model = FakeModel()
    _install_fake_transformers(monkeypatch, model, processor)
    adapter = TransformersAdapter("Qwen/Qwen2.5-VL-3B-Instruct")

    response = adapter.generate([TextPart("Question")])

    assert response.text == "x"
    assert response.raw_text == "x<|im_end|>"
    assert processor.decode_options == [False, True]


def test_transformers_results_are_isolated_from_other_providers(
    monkeypatch: Any, tmp_path: Path
) -> None:
    processor = FakeProcessor()
    model = FakeModel()
    _install_fake_transformers(monkeypatch, model, processor)
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")
    item = MMMUItem(
        id="provider_scope",
        subject="Math",
        discipline="Science",
        question_type="multiple-choice",
        question="Which answer is correct?",
        options=["First", "Second"],
        answer="B",
        images=[],
    )
    other_provider_path = tmp_path / (
        f"results_{sanitize_model_name(adapter.model_name)}_validation.jsonl"
    )
    other_provider_path.write_text(
        json.dumps(
            {
                "id": item.id,
                "model": adapter.model_name,
                "subject": item.subject,
                "discipline": item.discipline,
                "question_type": item.question_type,
                "gold_answer": item.answer,
                "predicted_answer": "B",
                "is_correct": True,
                "parse_failed": False,
                "is_fallback": False,
                "status": "success",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    summary = run_evaluation([item], adapter, output_dir=tmp_path, strict_parsing=True)

    assert summary["metrics"]["overall"]["n_total"] == 1
    assert summary["metrics"]["overall"]["n_correct"] == 1
    assert summary["results_jsonl"] != str(other_provider_path)


def test_cli_accepts_transformers_provider() -> None:
    args = parse_args(["--provider", "transformers", "--model", "local-model"])

    assert args.provider == "transformers"
    assert isinstance(build_adapter(args.provider, args.model), TransformersAdapter)


def test_transformers_resolved_checkpoint_identity_is_stable(
    monkeypatch: Any,
) -> None:
    import huggingface_hub

    processor = FakeProcessor()
    model = FakeModel()
    model.config = SimpleNamespace(_commit_hash="resolved-commit")  # type: ignore[attr-defined]
    _install_fake_transformers(monkeypatch, model, processor)
    received: dict[str, Any] = {}

    def model_info(*args: Any, **kwargs: Any) -> SimpleNamespace:
        received.update(kwargs)
        return SimpleNamespace(sha="resolved-commit")

    monkeypatch.setattr(
        huggingface_hub.HfApi,
        "model_info",
        model_info,
    )
    adapter = TransformersAdapter("meta-models/Muse-Glimmer-30B")

    assert adapter.checkpoint_revision == "main"
    assert adapter.resolve_checkpoint_identity() == "resolved-commit"
    assert adapter.checkpoint_revision == "resolved-commit"
    assert received["timeout"] == 10.0
