"""Acceptance tests aligned with docs/spec.md Section 5.2."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from mmmu_benchmark.adapters.base import (
    BaseAdapter,
    GeminiSafetyError,
    ModelResponse,
    RetryableAPIError,
    RunWideInitializationError,
)
from mmmu_benchmark.dataset import ALL_SUBJECTS, SUBJECT_TO_DISCIPLINE, MMMUItem, stratified_sample
from mmmu_benchmark.metrics import compute_metrics
from mmmu_benchmark.parser import evaluate_response, get_mcq_candidates
from mmmu_benchmark.prompt import ImagePart, TextPart, build_prompt_parts
from mmmu_benchmark.runner import estimate_cost, run_evaluation, sanitize_model_name


def _make_item(
    q_id: str,
    subject: str = "Math",
    discipline: str = "Science",
    q_type: str = "multiple-choice",
    options: list[str] | None = None,
    answer: str = "A",
    num_images: int = 1,
) -> MMMUItem:
    imgs = [Image.new("RGB", (16, 16), color=(i * 40, 10, 10)) for i in range(num_images)]
    return MMMUItem(
        id=q_id,
        subject=subject,
        discipline=discipline,
        question_type=q_type,
        question=f"Question {q_id} <image 1>",
        options=options if options is not None else ["opt1", "opt2", "opt3", "opt4"],
        answer=answer,
        images=imgs,
    )


class MockAdapter(BaseAdapter):
    """Programmable mock adapter for deterministic testing."""

    def __init__(self, behaviors: dict[str, list[object]]) -> None:
        super().__init__("mock-model")
        self.behaviors = behaviors
        self.calls: dict[str, int] = {}

    def generate(
        self,
        prompt_parts: list[object],
        *,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_tokens: int = 2048,
    ) -> ModelResponse:
        text = " ".join(p.text for p in prompt_parts if isinstance(p, TextPart))
        q_id = next(k for k in self.behaviors if f"Question {k} " in text)
        idx = self.calls.get(q_id, 0)
        self.calls[q_id] = idx + 1
        seq = self.behaviors[q_id]
        outcome = seq[min(idx, len(seq) - 1)]
        if isinstance(outcome, Exception):
            raise outcome
        return ModelResponse(text=str(outcome), input_tokens=10, output_tokens=5)


def test_1_mcq_dynamic_options_and_seeded_fallback() -> None:
    """Criterion 1: Dynamic O_i (2 to 9 options) and deterministic seeded fallback."""
    for n_opts in (2, 5, 9):
        opts = [f"choice_{i}" for i in range(n_opts)]
        cands = get_mcq_candidates(opts)
        assert len(cands) == n_opts

        res1 = evaluate_response(
            "No valid option is stated.",
            "multiple-choice",
            "A",
            opts,
            question_id=f"q_{n_opts}",
            strict_parsing=False,
            random_seed=42,
        )
        res2 = evaluate_response(
            "No valid option is stated.",
            "multiple-choice",
            "A",
            opts,
            question_id=f"q_{n_opts}",
            strict_parsing=False,
            random_seed=42,
        )
        assert res1.parse_failed is True
        assert res1.is_fallback is True
        assert res1.predicted_answer in cands
        assert res1.predicted_answer == res2.predicted_answer


def test_2_open_ended_zero_fallback_and_normalization() -> None:
    """Criterion 2: Open-ended unparseable -> 0 regardless of strict_parsing; normalization."""
    for strict in (False, True):
        empty_res = evaluate_response(
            "",
            "open",
            "42",
            [],
            question_id="open_empty",
            strict_parsing=strict,
        )
        assert empty_res.is_correct is False
        assert empty_res.is_fallback is False
        assert empty_res.parse_failed is True

    frac_res = evaluate_response(
        r"Therefore, the value is \boxed{\frac{1}{2}}.",
        "open",
        "0.5",
        [],
        question_id="open_frac",
    )
    assert frac_res.is_correct is True
    assert frac_res.parse_failed is False


def test_3_statistical_independence_of_parse_failure_and_accuracy(tmp_path: Path) -> None:
    """Criterion 3: Lucky fallback increments both parse_failure_count and N_correct."""
    # Find a question_id whose seeded fallback on 2 options ["o1", "o2"] hits "B"
    target_id = None
    for idx in range(50):
        qid = f"lucky_{idx}"
        probe = evaluate_response(
            "unparseable output",
            "multiple-choice",
            "B",
            ["o1", "o2"],
            question_id=qid,
            strict_parsing=False,
            random_seed=42,
        )
        if probe.is_correct:
            target_id = qid
            break
    assert target_id is not None

    items = [
        _make_item(target_id, options=["o1", "o2"], answer="B"),
        _make_item("clean_ok", options=["o1", "o2"], answer="A"),
    ]
    adapter = MockAdapter(
        {
            target_id: ["unparseable output"],
            "clean_ok": [r"\boxed{A}"],
        }
    )
    summary = run_evaluation(
        items,
        adapter,
        output_dir=tmp_path,
        strict_parsing=False,
        random_seed=42,
        sleep_fn=lambda _: None,
    )
    overall = summary["metrics"]["overall"]
    assert overall["n_total"] == 2
    assert overall["n_correct"] == 2
    assert overall["n_strict_correct"] == 1
    assert overall["parse_failure_count"] == 1
    assert overall["acc_official"] == 1.0
    assert overall["acc_strict"] == 0.5


def test_4_retry_and_error_isolation(tmp_path: Path) -> None:
    """Criterion 4: 3 retries (4 attempts) succeed; 4 failures isolate as api_error."""
    items = [
        _make_item("q_retry_ok", answer="A"),
        _make_item("q_always_fail", answer="A"),
        _make_item("q_after_fail", answer="B"),
    ]
    adapter = MockAdapter(
        {
            "q_retry_ok": [
                RetryableAPIError("429"),
                RetryableAPIError("503"),
                RetryableAPIError("429"),
                r"\boxed{A}",
            ],
            "q_always_fail": [
                RetryableAPIError("503"),
                RetryableAPIError("503"),
                RetryableAPIError("503"),
                RetryableAPIError("503"),
            ],
            "q_after_fail": [r"\boxed{B}"],
        }
    )
    summary = run_evaluation(
        items,
        adapter,
        output_dir=tmp_path,
        max_retries=3,
        sleep_fn=lambda _: None,
    )
    assert adapter.calls["q_retry_ok"] == 4
    assert adapter.calls["q_always_fail"] == 4
    assert adapter.calls["q_after_fail"] == 1

    overall = summary["metrics"]["overall"]
    assert overall["n_total"] == 3
    assert overall["n_correct"] == 2
    assert overall["api_error_count"] == 1
    assert overall["parse_failure_count"] == 0


def test_5_resume_and_no_double_counting(tmp_path: Path) -> None:
    """Criterion 5: Resume skips succeeded items and never double-counts."""
    items = [_make_item(f"q_{i}", answer="A") for i in range(4)]

    # Pre-populate 2 completed records in JSONL (simulating 50% interruption)
    jsonl_path = tmp_path / "results_mock-model_validation.jsonl"
    pre_records = [
        {
            "id": "q_0",
            "subject": "Math",
            "discipline": "Science",
            "question_type": "multiple-choice",
            "gold_answer": "A",
            "predicted_answer": "A",
            "is_correct": True,
            "parse_failed": False,
            "is_fallback": False,
            "status": "success",
            "raw_response": r"\boxed{A}",
        },
        {
            "id": "q_1",
            "subject": "Math",
            "discipline": "Science",
            "question_type": "multiple-choice",
            "gold_answer": "A",
            "predicted_answer": "B",
            "is_correct": False,
            "parse_failed": False,
            "is_fallback": False,
            "status": "success",
            "raw_response": r"\boxed{B}",
        },
    ]
    jsonl_path.write_text(
        "\n".join(json.dumps(r) for r in pre_records) + "\n",
        encoding="utf-8",
    )

    adapter = MockAdapter(
        {
            "q_0": [r"\boxed{A}"],
            "q_1": [r"\boxed{A}"],
            "q_2": [r"\boxed{A}"],
            "q_3": [r"\boxed{A}"],
        }
    )
    summary = run_evaluation(items, adapter, output_dir=tmp_path, resume=True)
    assert "q_0" not in adapter.calls
    assert "q_1" not in adapter.calls
    assert adapter.calls["q_2"] == 1
    assert adapter.calls["q_3"] == 1
    assert summary["metrics"]["overall"]["n_total"] == 4
    assert summary["metrics"]["overall"]["n_correct"] == 3


def test_6_thinking_tag_stripping() -> None:
    """Criterion 6: Strip <think>...</think> and ignore distractor (A), extract (B)."""
    raw = "<think>答案可能是 (A)，但經過驗算應該是 (B)</think>\n最終答案：(B)"
    res = evaluate_response(
        raw,
        "multiple-choice",
        "B",
        ["optA", "optB", "optC", "optD"],
        question_id="think_test",
    )
    assert res.predicted_answer == "B"
    assert res.is_correct is True
    assert res.parse_failed is False


def test_7_micro_average_and_subject_breakdown() -> None:
    """Criterion 7: Micro-average overall and 30-subject breakdown."""
    records = [
        {
            "id": "1",
            "subject": "Art",
            "discipline": "Art & Design",
            "is_correct": True,
            "parse_failed": False,
            "status": "success",
        },
        {
            "id": "2",
            "subject": "Art",
            "discipline": "Art & Design",
            "is_correct": False,
            "parse_failed": False,
            "status": "success",
        },
        {
            "id": "3",
            "subject": "Math",
            "discipline": "Science",
            "is_correct": True,
            "parse_failed": False,
            "status": "success",
        },
    ]
    metrics = compute_metrics(records)
    assert len(metrics["subject_breakdown"]) == len(ALL_SUBJECTS)
    assert metrics["overall"]["acc_official"] == round(2 / 3, 6)
    assert metrics["subject_breakdown"]["Art"]["acc_official"] == 0.5
    assert metrics["subject_breakdown"]["Math"]["acc_official"] == 1.0


def test_interleaved_multi_image_order() -> None:
    """Verify image_1..image_7 order and interleaved positions are preserved."""
    img1 = Image.new("RGB", (8, 8), color=(10, 0, 0))
    img2 = Image.new("RGB", (8, 8), color=(20, 0, 0))
    item = MMMUItem(
        id="multi_img",
        subject="Physics",
        discipline="Science",
        question_type="multiple-choice",
        question="Compare <image 1> with <image 2>.",
        options=["Same", "Different"],
        answer="A",
        images=[img1, img2],
    )
    parts = build_prompt_parts(item)
    img_parts = [p for p in parts if isinstance(p, ImagePart)]
    assert [p.index for p in img_parts] == [1, 2]


def test_stratified_sample_covers_subjects() -> None:
    """Verify stratified sampling covers all subjects deterministically."""
    items = [
        _make_item(f"{subj}_{i}", subject=subj)
        for subj in ALL_SUBJECTS
        for i in range(4)
    ]
    s1 = stratified_sample(items, n=60, seed=42)
    s2 = stratified_sample(items, n=60, seed=42)
    assert len(s1) == 60
    assert [x.id for x in s1] == [x.id for x in s2]
    assert len({x.subject for x in s1}) == len(ALL_SUBJECTS)


def test_distinct_model_names_do_not_collide_on_resume(tmp_path: Path) -> None:
    """Distinct model names like qwen3:8b and qwen3_8b must not share JSONL files."""
    items = [_make_item("q_col", answer="A")]
    adapter1 = MockAdapter({"q_col": [r"\boxed{A}"]})
    adapter1.model_name = "qwen3:8b"
    res1 = run_evaluation(items, adapter1, output_dir=tmp_path, resume=True)

    adapter2 = MockAdapter({"q_col": [r"\boxed{B}"]})
    adapter2.model_name = "qwen3_8b"
    res2 = run_evaluation(items, adapter2, output_dir=tmp_path, resume=True)

    assert res1["results_jsonl"] != res2["results_jsonl"]
    assert res1["metrics"]["overall"]["n_correct"] == 1
    assert res2["metrics"]["overall"]["n_correct"] == 0


def test_transformers_checkpoint_revisions_use_separate_result_files(
    tmp_path: Path,
) -> None:
    item = _make_item("q_checkpoint", answer="A")

    class CheckpointAdapter(MockAdapter):
        def __init__(self, revision: str) -> None:
            super().__init__({"q_checkpoint": [r"\boxed{A}"]})
            self.provider = "transformers"
            self.checkpoint_revision = revision

        def resolve_checkpoint_identity(self) -> str:
            return self.checkpoint_revision

    adapter_a = CheckpointAdapter("commit-a")
    adapter_b = CheckpointAdapter("commit-b")

    result_a = run_evaluation(
        [item],
        adapter_a,
        output_dir=tmp_path,
        resume=False,
    )
    result_b = run_evaluation(
        [item],
        adapter_b,
        output_dir=tmp_path,
        resume=False,
    )

    assert result_a["results_jsonl"] != result_b["results_jsonl"]


def test_append_adds_missing_newline_separator(tmp_path: Path) -> None:
    """Appending to a valid JSONL lacking a trailing newline inserts a separator."""
    items = [_make_item("q_0", answer="A"), _make_item("q_1", answer="A")]
    jsonl_path = tmp_path / "results_mock-model_validation.jsonl"
    first_rec = {
        "id": "q_0",
        "model": "mock-model",
        "subject": "Math",
        "discipline": "Science",
        "question_type": "multiple-choice",
        "gold_answer": "A",
        "predicted_answer": "A",
        "is_correct": True,
        "parse_failed": False,
        "is_fallback": False,
        "strict_parsing": False,
        "random_seed": 42,
        "status": "success",
        "raw_response": r"\boxed{A}",
    }
    # Write without trailing newline
    jsonl_path.write_text(json.dumps(first_rec), encoding="utf-8")

    adapter = MockAdapter({"q_1": [r"\boxed{A}"]})
    summary = run_evaluation(items, adapter, output_dir=tmp_path, resume=True)
    assert summary["metrics"]["overall"]["n_total"] == 2
    assert summary["metrics"]["overall"]["n_correct"] == 2


def test_resume_uses_latest_record_status_matching_scoring(tmp_path: Path) -> None:
    """Resume must inspect the latest record per id, matching deduplicate_records."""
    items = [_make_item("q_flip", answer="A")]
    jsonl_path = tmp_path / "results_mock-model_validation.jsonl"
    older_success = {
        "id": "q_flip",
        "subject": "Math",
        "discipline": "Science",
        "question_type": "multiple-choice",
        "gold_answer": "A",
        "predicted_answer": "A",
        "is_correct": True,
        "parse_failed": True,
        "is_fallback": True,
        "status": "success",
    }
    newer_error = {
        "id": "q_flip",
        "subject": "Math",
        "discipline": "Science",
        "question_type": "multiple-choice",
        "gold_answer": "A",
        "predicted_answer": None,
        "is_correct": False,
        "parse_failed": False,
        "is_fallback": False,
        "status": "api_error",
    }
    jsonl_path.write_text(
        json.dumps(older_success) + "\n" + json.dumps(newer_error) + "\n",
        encoding="utf-8",
    )

    adapter = MockAdapter({"q_flip": [r"\boxed{A}"]})
    summary = run_evaluation(
        items, adapter, output_dir=tmp_path, strict_parsing=False, resume=True
    )
    assert adapter.calls["q_flip"] == 1
    assert summary["metrics"]["overall"]["n_correct"] == 1
    assert summary["metrics"]["overall"]["api_error_count"] == 0


def test_last_matching_option_text_selected() -> None:
    """When multiple option texts appear in response, select the last occurring one."""
    res = evaluate_response(
        "red was my first thought, but the correct color is blue.",
        "multiple-choice",
        "B",
        ["red", "blue"],
        question_id="q_last_opt",
        strict_parsing=True,
    )
    assert res.predicted_answer == "B"
    assert res.is_correct is True
    assert res.parse_failed is False


def test_rescore_saved_response_when_gold_answer_changes(tmp_path: Path) -> None:
    """Resume skips inference but rescores saved raw_response against updated gold answer."""
    items_v1 = [_make_item("q_gold", options=["opt1", "opt2"], answer="B")]
    adapter1 = MockAdapter({"q_gold": ["Answer: A"]})
    summary1 = run_evaluation(items_v1, adapter1, output_dir=tmp_path, resume=True)
    assert summary1["metrics"]["overall"]["n_correct"] == 0

    # Dataset gold answer corrected from B to A; same parsing settings on resume
    items_v2 = [_make_item("q_gold", options=["opt1", "opt2"], answer="A")]
    adapter2 = MockAdapter({"q_gold": [r"\boxed{B}"]})
    summary2 = run_evaluation(items_v2, adapter2, output_dir=tmp_path, resume=True)
    assert "q_gold" not in adapter2.calls
    assert summary2["metrics"]["overall"]["n_correct"] == 1


def test_7b_official_reference_comparison_all_30_subjects(tmp_path: Path) -> None:
    """Criterion 7: Production path matches official MMMU reference across all 30 subjects."""
    items: list[MMMUItem] = []
    behaviors: dict[str, list[object]] = {}
    expected_subject_acc: dict[str, float] = {}

    for idx, subj in enumerate(ALL_SUBJECTS):
        disc = SUBJECT_TO_DISCIPLINE[subj]
        q_mcq = _make_item(f"{subj}_mcq", subject=subj, discipline=disc, answer="B")
        q_open = _make_item(
            f"{subj}_open",
            subject=subj,
            discipline=disc,
            q_type="open",
            options=[],
            answer="42" if idx % 2 == 0 else "Paris",
        )
        items.extend([q_mcq, q_open])

        # Every subject gets MCQ right; even-indexed subjects get open-ended right
        # (with units/prose matching official eval_utils.py)
        behaviors[q_mcq.id] = [r"Answer: B"]
        if idx % 2 == 0:
            behaviors[q_open.id] = [r"\boxed{42.00 meters}"]
            expected_subject_acc[subj] = 1.0
        else:
            behaviors[q_open.id] = [r"\boxed{London}"]
            expected_subject_acc[subj] = 0.5

    adapter = MockAdapter(behaviors)
    summary = run_evaluation(items, adapter, output_dir=tmp_path, strict_parsing=True)
    metrics = summary["metrics"]

    # 30 MCQs + 15 Open correct out of 60 total => 45/60 = 0.75 (micro-average)
    assert metrics["overall"]["n_total"] == 60
    assert metrics["overall"]["n_correct"] == 45
    assert metrics["overall"]["acc_official"] == 0.75
    for subj, exp_acc in expected_subject_acc.items():
        assert metrics["subject_breakdown"][subj]["acc_official"] == exp_acc


def test_standalone_I_is_valid_for_nine_options() -> None:
    options = [f"choice_{i}" for i in range(9)]
    result = evaluate_response(
        "Final answer:\nI",
        "multiple-choice",
        "I",
        options,
        question_id="q_i",
        strict_parsing=True,
    )
    assert result.predicted_answer == "I"
    assert result.is_correct is True
    assert result.parse_failed is False


def test_actual_attempts_for_non_retryable_and_retry_exhaustion(tmp_path: Path) -> None:
    items = [
        _make_item("non_retry", answer="A"),
        _make_item("retry_then_terminal", answer="A"),
        _make_item("retry_exhaust", answer="A"),
    ]

    class NonRetryAdapter(MockAdapter):
        def generate(self, *args: object, **kwargs: object) -> ModelResponse:
            text = " ".join(p.text for p in args[0] if isinstance(p, TextPart))
            if "non_retry" in text:
                qid = "non_retry"
            elif "retry_then_terminal" in text:
                qid = "retry_then_terminal"
            else:
                qid = "retry_exhaust"
            self.calls[qid] = self.calls.get(qid, 0) + 1
            if qid == "non_retry":
                raise ValueError("bad request")
            if qid == "retry_then_terminal":
                if self.calls[qid] == 1:
                    raise RetryableAPIError("503")
                raise ValueError("400 terminal")
            raise RetryableAPIError("503")

    adapter = NonRetryAdapter(
        {
            "non_retry": [ValueError("bad request")],
            "retry_then_terminal": [RetryableAPIError("503"), ValueError("400")],
            "retry_exhaust": [RetryableAPIError("503")],
        }
    )
    summary = run_evaluation(
        items,
        adapter,
        output_dir=tmp_path,
        max_retries=3,
        sleep_fn=lambda _: None,
    )
    records = [
        json.loads(line)
        for line in Path(summary["results_jsonl"]).read_text(encoding="utf-8").splitlines()
    ]
    attempts = {record["id"]: record["attempts"] for record in records}
    assert attempts == {
        "non_retry": 1,
        "retry_then_terminal": 2,
        "retry_exhaust": 4,
    }


def test_unknown_model_cost_requires_explicit_budget(tmp_path: Path) -> None:
    item = _make_item("q_unknown")
    adapter = MockAdapter({"q_unknown": [r"\boxed{A}"]})
    adapter.model_name = "unlisted-model"
    cost = estimate_cost([item], "unlisted-model", max_tokens=2048, max_retries=3)
    assert cost["pricing_known"] is False
    assert cost["estimated_cost_usd"] is None
    assert cost["estimated_attempts_per_item"] == 4
    try:
        run_evaluation(
            [item],
            adapter,
            output_dir=tmp_path,
            max_budget_usd=0,
        )
    except RuntimeError as exc:
        assert "no known price entry" in str(exc)
    else:
        raise AssertionError("Unknown-model budget=0 must be rejected")


def test_result_identity_requires_full_identity_and_raw_response(tmp_path: Path) -> None:
    item = _make_item("q_identity")
    jsonl_path = tmp_path / (
        f"results_{sanitize_model_name('gemini:shared-model')}_validation.jsonl"
    )
    jsonl_path.write_text(
        json.dumps(
            {
                "id": "q_identity",
                "provider": "gemini",
                "model": "shared-model",
                "checkpoint_revision": None,
                "status": "success",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    adapter = MockAdapter({"q_identity": [r"\boxed{A}"]})
    adapter.provider = "gemini"
    adapter.model_name = "shared-model"
    summary = run_evaluation([item], adapter, output_dir=tmp_path, resume=True)
    assert adapter.calls["q_identity"] == 1
    assert summary["results_jsonl"] == str(jsonl_path)
    assert summary["metrics"]["overall"]["n_total"] == 1


def test_no_resume_removes_old_summary(tmp_path: Path) -> None:
    item = _make_item("q_overwrite")
    old_jsonl = tmp_path / "results_mock-model_validation.jsonl"
    old_jsonl.write_text(json.dumps({"id": "old", "status": "success"}) + "\n")
    old_summary = tmp_path / "summary_mock-model_validation.json"
    old_summary.write_text(json.dumps({"stale": True}))
    adapter = MockAdapter({"q_overwrite": [r"\boxed{A}"]})

    summary = run_evaluation(
        [item],
        adapter,
        output_dir=tmp_path,
        resume=False,
    )
    assert old_summary.exists()
    assert json.loads(old_summary.read_text())["metrics"]["overall"]["n_total"] == 1
    assert summary["metrics"]["overall"]["n_correct"] == 1


def test_checkpoint_resolution_retries_transient_failure(tmp_path: Path) -> None:
    item = _make_item("q_resolve", answer="A")

    class ResolvingAdapter(MockAdapter):
        def __init__(self) -> None:
            super().__init__({"q_resolve": [r"\boxed{A}"]})
            self.provider = "transformers"
            self.checkpoint_revision = "main"
            self.resolution_attempts = 0

        def resolve_checkpoint_identity(self) -> str:
            self.resolution_attempts += 1
            if self.resolution_attempts == 1:
                raise RetryableAPIError("hub transient")
            return "resolved-commit"

    adapter = ResolvingAdapter()
    summary = run_evaluation(
        [item],
        adapter,
        output_dir=tmp_path,
        max_retries=3,
        sleep_fn=lambda _: None,
    )

    assert adapter.resolution_attempts == 2
    assert summary["metrics"]["overall"]["n_correct"] == 1


def test_checkpoint_resolution_exhausts_retries(tmp_path: Path) -> None:
    item = _make_item("q_resolve_fail", answer="A")

    class ResolvingAdapter(MockAdapter):
        def __init__(self) -> None:
            super().__init__({"q_resolve_fail": [r"\boxed{A}"]})
            self.provider = "transformers"
            self.checkpoint_revision = "main"
            self.resolution_attempts = 0

        def resolve_checkpoint_identity(self) -> str:
            self.resolution_attempts += 1
            raise RetryableAPIError("hub transient")

    adapter = ResolvingAdapter()
    try:
        run_evaluation(
            [item],
            adapter,
            output_dir=tmp_path,
            max_retries=3,
            sleep_fn=lambda _: None,
        )
    except RunWideInitializationError:
        pass
    else:
        raise AssertionError("Exhausted checkpoint resolution must fail closed")
    assert adapter.resolution_attempts == 4


def test_gemini_safety_is_api_error_without_fallback(tmp_path: Path) -> None:
    item = _make_item("q_safety", answer="A")

    class SafetyAdapter(MockAdapter):
        def generate(self, *args: object, **kwargs: object) -> ModelResponse:
            raise GeminiSafetyError("safety blocked")

    adapter = SafetyAdapter({"q_safety": ["unused"]})
    summary = run_evaluation(
        [item],
        adapter,
        output_dir=tmp_path,
        sleep_fn=lambda _: None,
    )
    overall = summary["metrics"]["overall"]
    assert overall["api_error_count"] == 1
    assert overall["parse_failure_count"] == 0
    assert overall["n_correct"] == 0


def test_checkpoint_identity_resolution_keeps_current_run_api_errors(tmp_path: Path) -> None:
    items = [
        _make_item("checkpoint_error", answer="A"),
        _make_item("checkpoint_success", answer="A"),
    ]

    class ResolvingAdapter(MockAdapter):
        def __init__(self) -> None:
            super().__init__(
                {
                    "checkpoint_error": [RetryableAPIError("503")] * 4,
                    "checkpoint_success": [r"\boxed{A}"],
                }
            )
            self.provider = "transformers"
            self.checkpoint_revision = "main"
            self.resolution_calls = 0

        def resolve_checkpoint_identity(self) -> str:
            self.resolution_calls += 1
            if self.resolution_calls == 1:
                return "main"
            return "resolved-commit"

    adapter = ResolvingAdapter()
    summary = run_evaluation(
        items,
        adapter,
        output_dir=tmp_path,
        max_retries=3,
        sleep_fn=lambda _: None,
    )

    overall = summary["metrics"]["overall"]
    assert overall["n_total"] == 2
    assert overall["n_correct"] == 1
    assert overall["api_error_count"] == 1


@pytest.mark.parametrize(
    "extra",
    [
        ["--max-retries", "-1"],
        ["--max-tokens", "0"],
        ["--max-budget-usd", "-0.01"],
    ],
)
def test_cli_rejects_invalid_numeric_values(extra: list[str]) -> None:
    from mmmu_benchmark.cli import parse_args

    with pytest.raises(SystemExit):
        parse_args(["--provider", "gemini", "--model", "gemma"] + extra)


