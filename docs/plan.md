# MMMU Benchmark Implementation Plan

## 1. Architecture & Package Layout
- `src/mmmu_benchmark/`
  - `cli.py`: CLI entrypoint (`--model`, `--provider`, `--split`, `--smoke-test`, `--limit`, `--dry-run`, `--max-budget-usd`, `--strict-parsing`, `--max-retries`, `--random-seed`, `--output-dir`, `--resume`).
  - `dataset.py`: Load `MMMU/MMMU` dataset via HuggingFace `datasets`, map 30 subjects to 6 official disciplines, and perform deterministic stratified sampling (`--smoke-test`, default `N=60`).
  - `prompt.py`: Build unified MMMU prompts (question, `(A) ...` options, prompt suffix) and preserve `image_1`..`image_7` order and interleaved markers.
  - `adapters/`: Model adapters (`base.py`, `gemini.py`, `ollama.py`) with uniform deterministic decoding (`temperature=0.0`, `top_p=1.0`, `max_tokens >= 2048`).
  - `parser.py`: Strip `<think>...</think>` reasoning blocks; dynamic MCQ candidate extraction ($O_i$) with seeded uniform random fallback (`random_seed=42`); official MMMU open-ended normalization with zero fallback; independent `parse_failed` tracking.
  - `metrics.py`: Dual-track accuracy (`Acc_official`, `Acc_strict`, `Rate_parse_fail`), `api_error_count`, and micro-average Overall / 6-Discipline / 30-Subject `subject_breakdown` aligned with MMMU `eval.py`.
  - `runner.py`: Exponential backoff (`DEFAULT_MAX_RETRIES=3`, max 4 attempts, `base_delay=2.0s` + jitter), `api_error` isolation, per-question JSONL persistence (`results_{model}_{split}.jsonl`), deduplicated resume, and `--dry-run` / `--max-budget-usd` budget guard.
- `tests/`: Unit and integration tests covering all 7 Acceptance Criteria in `docs/spec.md`.

## 2. Execution Order
1. **Environment & CI**: Set up `uv` virtual environment, `requirements.txt`, `pyproject.toml`, and GitHub Actions CI (`.github/workflows/ci.yml`).
2. **Core MVP**: Implement `dataset.py`, `prompt.py`, `parser.py`, `metrics.py`, `adapters/`, `runner.py`, and `cli.py`.
3. **Tests & Documentation**: Write `pytest` suite verifying all 7 acceptance criteria in `docs/spec.md`, plus `README.md`.
4. **PR & CI**: Push branch, open PR against `main`, verify GitHub Actions CI and CodeRabbit review.
5. **Validation Runs**:
   - `--dry-run` cost & count verification.
   - 1–2 question sanity run on Gemma (Gemini API) and Qwen (local Ollama).
   - 60-question stratified smoke test on both models, saving per-question JSONL and summary reports.
   - Full 900-question run awaits user confirmation.
