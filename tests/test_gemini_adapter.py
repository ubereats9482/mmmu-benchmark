from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from mmmu_benchmark.adapters.base import GeminiSafetyError
from mmmu_benchmark.adapters.gemini import GeminiAdapter
from mmmu_benchmark.prompt import TextPart


def _make_adapter(monkeypatch: Any, response: Any) -> GeminiAdapter:
    adapter = GeminiAdapter("gemma-3-27b-it", api_key="test-key")
    adapter.client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda **_: response)
    )
    return adapter


def test_gemini_prompt_feedback_safety_is_not_parse_success(monkeypatch: Any) -> None:
    response = SimpleNamespace(
        prompt_feedback=SimpleNamespace(
            block_reason=SimpleNamespace(name="SAFETY")
        ),
        candidates=[],
        usage_metadata=None,
        text=None,
    )
    adapter = _make_adapter(monkeypatch, response)

    try:
        adapter.generate([TextPart("blocked")])
    except GeminiSafetyError as exc:
        assert "safety" in str(exc).lower()
    else:
        raise AssertionError("Prompt safety block must raise GeminiSafetyError")


def test_gemini_candidate_safety_finish_is_not_retryable(monkeypatch: Any) -> None:
    response = SimpleNamespace(
        prompt_feedback=None,
        candidates=[
            SimpleNamespace(
                finish_reason=SimpleNamespace(name="PROHIBITED_CONTENT"),
                content=None,
            )
        ],
        usage_metadata=None,
        text=None,
    )
    adapter = _make_adapter(monkeypatch, response)

    try:
        adapter.generate([TextPart("blocked")])
    except GeminiSafetyError:
        pass
    else:
        raise AssertionError("Candidate safety block must raise GeminiSafetyError")


def test_gemma_thinking_tokens_are_included(monkeypatch: Any) -> None:
    response = SimpleNamespace(
        prompt_feedback=None,
        candidates=[
            SimpleNamespace(
                finish_reason=SimpleNamespace(name="STOP"),
                content=SimpleNamespace(
                    parts=[
                        SimpleNamespace(text="deep reasoning", thought=True),
                        SimpleNamespace(text="A", thought=False),
                    ]
                ),
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=5,
            thoughts_token_count=75,
        ),
        text="A",
    )
    adapter = _make_adapter(monkeypatch, response)

    result = adapter.generate([TextPart("question")], max_tokens=8192)

    assert result.input_tokens == 100
    assert result.output_tokens == 80
    assert "<think>deep reasoning</think>" in result.text


def test_gemma_max_tokens_without_answer_reports_token_limit(monkeypatch: Any) -> None:
    response = SimpleNamespace(
        prompt_feedback=None,
        candidates=[
            SimpleNamespace(
                finish_reason=SimpleNamespace(name="MAX_TOKENS"),
                content=SimpleNamespace(
                    parts=[SimpleNamespace(text="only thinking", thought=True)]
                ),
            )
        ],
        usage_metadata=SimpleNamespace(
            prompt_token_count=100,
            candidates_token_count=0,
            thoughts_token_count=8191,
        ),
        text=None,
    )
    adapter = _make_adapter(monkeypatch, response)

    result = adapter.generate([TextPart("question")], max_tokens=8192)

    assert result.output_tokens == 8192
    assert result.text.startswith("<think>")
