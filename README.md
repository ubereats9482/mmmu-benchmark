# MMMU Benchmark

Automated evaluation framework for the **MMMU (Massive Multi-discipline Multimodal Understanding)** benchmark, aligned with official MMMU evaluation scripts (`docs/spec.md`).

## Features
- **Official Alignment**: Dynamic multiple-choice candidate extraction ($O_i$), open-ended normalization, and micro-average aggregation across 6 disciplines and 30 subjects.
- **Dual-Track Accuracy**: Reports both **Official-Aligned Accuracy** ($\text{Acc}_{\text{official}}$, with seeded uniform random fallback for MCQs) and **Strict-Parsing Accuracy** ($\text{Acc}_{\text{strict}}$, no fallback), plus `parse_failure_count` and `api_error_count`.
- **Thinking-Tag Stripping**: Strips `<think>...</think>` reasoning blocks before answer extraction while preserving raw responses in JSONL logs.
- **Resilience & Resume**: Exponential backoff (`DEFAULT_MAX_RETRIES = 3`, max 4 attempts), per-question JSONL persistence, and deduplicated resume.
- **Cost Control**: Supports `--smoke-test` (60-question stratified sampling), `--dry-run`, and `--max-budget-usd`.

## Environment Setup

This project uses `uv` with Python 3.11 and `requirements.txt` / `pyproject.toml`.

```bash
# 1. Create virtual environment and install dependencies
uv venv .venv --python 3.11
uv pip install -r requirements.txt
uv pip install -e . --no-deps

# 2. Configure API keys
cp .env.example .env
# Edit .env and fill in GEMINI_API_KEY (and HF_TOKEN if needed)
```

The local Transformers provider is optional. Install it separately when needed:

```bash
uv pip install '.[transformers]'
```

It uses PyTorch, Accelerate, and Transformers 5.15 or newer with its vision
dependencies. The first non-dry run downloads the selected model checkpoint
from Hugging Face Hub; the `meta-models/Muse-Glimmer-30B` checkpoint is about
59.6 GB. Ensure the machine
has enough disk space and memory before starting inference. `--dry-run` does
not load the model or download its weights.

## Usage

### 1. Dry-Run (Cost & Token Estimation)
```bash
.venv/bin/mmmu-eval --provider gemini --model gemma-3-27b-it --smoke-test --dry-run
```

### 2. Sanity Check (1–2 Questions)
```bash
# Gemma via Gemini API
.venv/bin/mmmu-eval --provider gemini --model gemma-3-27b-it --smoke-test --limit 2

# Qwen via local Ollama
.venv/bin/mmmu-eval --provider ollama --model qwen3.8:27b-mlx --smoke-test --limit 2

# Muse Glimmer via local Hugging Face Transformers (downloads weights on first inference)
.venv/bin/mmmu-eval --provider transformers --model meta-models/Muse-Glimmer-30B --smoke-test --limit 5
```

### 3. Smoke Test (60 Stratified Questions)
```bash
.venv/bin/mmmu-eval --provider gemini --model gemma-3-27b-it --smoke-test
.venv/bin/mmmu-eval --provider ollama --model qwen3.8:27b-mlx --smoke-test
```

### 4. Full Validation Run (900 Questions)
```bash
.venv/bin/mmmu-eval --provider gemini --model gemma-3-27b-it --split validation
```

### Outputs
Each run writes to `results/` (configurable via `--output-dir`):
- `results_{model}_{split}.jsonl`: Per-question predictions, raw responses, parse/fallback flags, and token counts.
- `summary_{model}_{split}.json`: Overall, 6-discipline, and 30-subject micro-average metrics.

## Testing & Linting
```bash
.venv/bin/ruff check src tests
.venv/bin/pytest -v
```
