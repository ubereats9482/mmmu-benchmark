"""CLI entrypoint for MMMU Benchmark evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from dotenv import load_dotenv

from mmmu_benchmark.adapters import (
    BaseAdapter,
    GeminiAdapter,
    OllamaAdapter,
    TransformersAdapter,
)
from mmmu_benchmark.adapters.base import RunWideInitializationError
from mmmu_benchmark.dataset import load_mmmu_dataset, stratified_sample
from mmmu_benchmark.runner import DEFAULT_MAX_RETRIES, run_evaluation


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be > 0")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be >= 0")
    return parsed


def build_adapter(
    provider: str,
    model: str,
    *,
    checkpoint_revision: str = "main",
) -> BaseAdapter:
    """Instantiate the requested model adapter."""
    prov = provider.strip().lower()
    if prov == "gemini":
        return GeminiAdapter(model_name=model)
    if prov == "ollama":
        return OllamaAdapter(model_name=model)
    if prov == "transformers":
        return TransformersAdapter(model_name=model, revision=checkpoint_revision)
    raise ValueError(
        f"Unsupported provider: {provider}. Choose 'gemini', 'ollama', or 'transformers'."
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="mmmu-eval",
        description="Automated MMMU Benchmark evaluation aligned with official eval.py",
    )
    parser.add_argument(
        "--provider", required=True, choices=["gemini", "ollama", "transformers"]
    )
    parser.add_argument("--model", required=True, help="Model name (e.g. gemma-3-27b-it)")
    parser.add_argument("--split", default="validation", choices=["validation", "test", "dev"])
    parser.add_argument(
        "--subjects",
        nargs="+",
        default=None,
        help="Optional list of MMMU subjects to evaluate",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run stratified sampling across subjects (default N=60)",
    )
    parser.add_argument(
        "--sample-size",
        type=positive_int,
        default=60,
        help="Number of items for --smoke-test (default: 60)",
    )
    parser.add_argument(
        "--limit",
        type=non_negative_int,
        default=None,
        help="Optional hard limit on number of items (applied after sampling)",
    )
    parser.add_argument("--strict-parsing", action="store_true", help="Disable MCQ random fallback")
    parser.add_argument("--max-retries", type=non_negative_int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--max-tokens", type=positive_int, default=8192)
    parser.add_argument(
        "--checkpoint-revision",
        default="main",
        help="Transformers checkpoint revision (branch, tag, or commit)",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--no-resume", action="store_true", help="Overwrite existing JSONL results")
    parser.add_argument("--dry-run", action="store_true", help="Estimate tokens and cost only")
    parser.add_argument("--max-budget-usd", type=non_negative_float, default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_args(argv)

    items = load_mmmu_dataset(split=args.split, subjects=args.subjects)
    if args.smoke_test:
        items = stratified_sample(items, n=args.sample_size, seed=args.random_seed)
    if args.limit is not None:
        items = items[: args.limit]

    adapter = build_adapter(
        args.provider,
        args.model,
        checkpoint_revision=args.checkpoint_revision,
    )
    try:
        result = run_evaluation(
            items,
            adapter,
            split=args.split,
            output_dir=args.output_dir,
            strict_parsing=args.strict_parsing,
            max_retries=args.max_retries,
            random_seed=args.random_seed,
            max_tokens=args.max_tokens,
            resume=not args.no_resume,
            dry_run=args.dry_run,
            max_budget_usd=args.max_budget_usd,
        )
    except RunWideInitializationError as exc:
        print(json.dumps({"run_error": str(exc)}, indent=2, ensure_ascii=False))
        return 1
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
