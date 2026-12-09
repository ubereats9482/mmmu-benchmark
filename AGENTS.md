# MMMU Benchmark — Agent Guidelines

## Project Overview
Automated evaluation framework for the **MMMU (Massive Multi-discipline Multimodal Understanding)** benchmark, aligned with official MMMU evaluation scripts.
See `docs/spec.md` for the full specification.

## Key Principles
- **Official Alignment**: Strictly match MMMU `eval.py` for open-ended normalization, dynamic multiple-choice option extraction ($O_i$), and micro-average subject/discipline aggregation.
- **Dual-Track Accuracy**: Track both Official-Aligned Accuracy (with seeded random fallback for MCQs) and Strict-Parsing Accuracy (no fallback).
- **Resilience & Resume**: Exponential backoff (`DEFAULT_MAX_RETRIES = 3`, max 4 attempts), per-question JSONL persistence, and deduplicated resume.
- **Cost Control**: Support `--smoke-test` (stratified sampling) and `--dry-run` / `--max-budget-usd`.

## Environment & Secrets
- Never commit `.env` or any API keys.
- Use `.env.example` as the template for required environment variables.
