"""Evaluation runner with exponential backoff, JSONL persistence, resume, and cost guard."""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Callable

from tqdm import tqdm

from mmmu_benchmark.adapters.base import (
    BaseAdapter,
    ModelResponse,
    RetryableAPIError,
    RunWideInitializationError,
)
from mmmu_benchmark.dataset import MMMUItem
from mmmu_benchmark.metrics import compute_metrics, deduplicate_records
from mmmu_benchmark.parser import evaluate_response
from mmmu_benchmark.prompt import build_prompt_parts, build_prompt_text

try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]

try:
    import msvcrt
except ImportError:
    msvcrt = None  # type: ignore[assignment]


def _lock_exclusive(file_obj: Any) -> None:
    if fcntl is not None:
        fcntl.flock(file_obj.fileno(), fcntl.LOCK_EX)
        return
    if msvcrt is not None:
        file_obj.seek(0)
        if file_obj.read(1) == b"":
            file_obj.write(b"\0")
            file_obj.flush()
        file_obj.seek(0)
        msvcrt.locking(file_obj.fileno(), msvcrt.LK_LOCK, 1)



DEFAULT_MAX_RETRIES = 3
DEFAULT_BASE_DELAY = 2.0

# Approximate USD per 1M tokens (input, output) for dry-run cost estimation
MODEL_PRICING_PER_1M: dict[str, tuple[float, float]] = {
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemma-3-27b-it": (0.00, 0.00),  # Free tier / low cost via AI Studio
    "gemma-3-12b-it": (0.00, 0.00),
    "gemma-3-4b-it": (0.00, 0.00),
}


def sanitize_model_name(model_name: str) -> str:
    """Convert model name into a collision-free filesystem-safe identifier."""
    sanitized = re.sub(r"[^A-Za-z0-9._-]+", "_", model_name).strip("_") or "model"
    if sanitized != model_name:
        digest = hashlib.sha256(model_name.encode("utf-8")).hexdigest()[:8]
        return f"{sanitized}_{digest}"
    return sanitized


def load_jsonl_records(
    path: Path, *, recover_trailing: bool = False
) -> list[dict[str, Any]]:
    """Load existing JSONL records if file exists, optionally truncating a partial tail."""
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    raw_lines = path.read_bytes().splitlines(keepends=True)
    valid_end_offset = 0
    for idx, raw_line in enumerate(raw_lines):
        try:
            line = raw_line.decode("utf-8")
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
            valid_end_offset += len(raw_line)
        except (UnicodeDecodeError, json.JSONDecodeError):
            has_later_content = any(later.strip() for later in raw_lines[idx + 1 :])
            if recover_trailing and not has_later_content:
                with path.open("r+b") as f:
                    f.truncate(valid_end_offset)
                break
            raise
    return records


def estimate_cost(
    items: list[MMMUItem],
    model_name: str,
    *,
    max_tokens: int = 512,
    max_retries: int = DEFAULT_MAX_RETRIES,
) -> dict[str, Any]:
    """Estimate token usage and USD cost for a list of MMMU items."""
    est_in_tokens = 0
    for item in items:
        text_chars = len(build_prompt_text(item))
        # Rough estimate: ~4 chars/token + ~258 tokens per image
        est_in_tokens += (text_chars // 4) + (len(item.images) * 258)
    attempts_per_item = 1 + max(0, max_retries)
    est_out_tokens = len(items) * max_tokens
    est_input_with_retries = est_in_tokens * attempts_per_item
    est_output_with_retries = est_out_tokens * attempts_per_item
    pricing = MODEL_PRICING_PER_1M.get(model_name)
    unknown_pricing = pricing is None
    if unknown_pricing:
        est_usd = None
    else:
        in_price, out_price = pricing
        est_usd = (
            (est_input_with_retries / 1_000_000) * in_price
            + (est_output_with_retries / 1_000_000) * out_price
        )
    return {
        "total_items": len(items),
        "estimated_input_tokens": est_in_tokens,
        "estimated_output_tokens": est_out_tokens,
        "estimated_input_tokens_with_retries": est_input_with_retries,
        "estimated_output_tokens_with_retries": est_output_with_retries,
        "estimated_attempts_per_item": attempts_per_item,
        "pricing_known": not unknown_pricing,
        "estimated_cost_usd": None if est_usd is None else round(est_usd, 6),
        "estimate_note": (
            "Cost estimate assumes up to 1+--max-retries attempts "
            "and is not a billing limit."
        ),
    }


def call_with_retry(
    adapter: BaseAdapter,
    item: MMMUItem,
    *,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    max_tokens: int = 2048,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> tuple[ModelResponse, int]:
    """Execute adapter.generate with exponential backoff up to 1 + max_retries attempts."""
    prompt_parts = build_prompt_parts(item)
    total_attempts = 1 + max_retries
    last_exc: Exception | None = None

    for attempt in range(total_attempts):
        try:
            resp = adapter.generate(
                prompt_parts,
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
            )
            return resp, attempt + 1
        except RetryableAPIError as exc:
            last_exc = exc
            setattr(last_exc, "attempts", attempt + 1)
            if attempt < total_attempts - 1:
                jitter = random.uniform(0.0, 0.5)
                delay = base_delay * (2**attempt) + jitter
                sleep_fn(delay)
        except Exception as exc:
            # Non-retryable error: fail fast for this item
            setattr(exc, "attempts", attempt + 1)
            raise exc

    assert last_exc is not None
    setattr(last_exc, "attempts", total_attempts)
    raise last_exc


def run_evaluation(
    items: list[MMMUItem],
    adapter: BaseAdapter,
    *,
    split: str = "validation",
    output_dir: Path = Path("results"),
    strict_parsing: bool = False,
    max_retries: int = DEFAULT_MAX_RETRIES,
    base_delay: float = DEFAULT_BASE_DELAY,
    random_seed: int = 42,
    max_tokens: int = 2048,
    resume: bool = True,
    dry_run: bool = False,
    max_budget_usd: float | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Run MMMU evaluation on items with JSONL persistence, resume, and summary output."""
    cost_info = estimate_cost(
        items,
        adapter.model_name,
        max_tokens=max_tokens,
        max_retries=max_retries,
    )
    if max_budget_usd is not None:
        if not cost_info["pricing_known"]:
            raise RuntimeError(
                "Cannot enforce --max-budget-usd because the model has no known price entry "
                f"in MODEL_PRICING_PER_1M: {adapter.model_name}. "
                "Cost estimation is approximate and retries are included."
            )
        if cost_info["estimated_cost_usd"] > max_budget_usd:
            raise RuntimeError(
                f"Estimated cost ${cost_info['estimated_cost_usd']:.4f} exceeds "
                f"--max-budget-usd ${max_budget_usd:.4f}. "
                "This is an estimate, not an actual billing limit."
            )

    if dry_run:
        return {"dry_run": True, "cost_estimate": cost_info}

    output_dir.mkdir(parents=True, exist_ok=True)
    inference_identity = {
        "provider": getattr(adapter, "provider", "unknown"),
        "model": adapter.model_name,
        "checkpoint_revision": getattr(adapter, "checkpoint_revision", None),
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
    }
    resolver = getattr(adapter, "resolve_checkpoint_identity", None)
    if callable(resolver) and inference_identity["provider"] == "transformers":
        resolved_revision: str | None = None
        last_resolution_error: Exception | None = None
        for resolution_attempt in range(1 + max_retries):
            try:
                resolved_revision = resolver()
                break
            except RetryableAPIError as exc:
                last_resolution_error = exc
                if resolution_attempt < max_retries:
                    jitter = random.uniform(0.0, 0.5)
                    sleep_fn(base_delay * (2**resolution_attempt) + jitter)
        if resolved_revision is None:
            if last_resolution_error is not None:
                raise RunWideInitializationError(
                    "Cannot resolve checkpoint identity after "
                    f"{1 + max_retries} attempts: {last_resolution_error}"
                ) from last_resolution_error
            raise RunWideInitializationError(
                "Cannot resolve checkpoint identity"
            )
        if resolved_revision is not None:
            inference_identity["checkpoint_revision"] = str(resolved_revision)

    provider = inference_identity["provider"]
    identity_name = (
        adapter.result_key
        if provider == "unknown"
        else f"{provider}:{adapter.result_key}"
    )
    if provider == "transformers" and inference_identity["checkpoint_revision"]:
        identity_name = (
            f"{identity_name}:checkpoint:"
            f"{inference_identity['checkpoint_revision']}"
        )
    safe_model = sanitize_model_name(identity_name)
    jsonl_path = output_dir / f"results_{safe_model}_{split}.jsonl"
    summary_path = output_dir / f"summary_{safe_model}_{split}.json"
    lock_path = output_dir / f".{jsonl_path.name}.lock"
    current_run_ids: set[str] = set()

    with lock_path.open("a+b") as lock_file:
        _lock_exclusive(lock_file)
        # A summary is never authoritative for a partially rewritten JSONL.
        summary_path.unlink(missing_ok=True)

        existing_records = (
            load_jsonl_records(jsonl_path, recover_trailing=True) if resume else []
        )
        latest_by_id = deduplicate_records(existing_records)
        completed_ids: set[str] = set()
        for r in latest_by_id:
            if r.get("status") != "success":
                continue
            if not isinstance(r.get("raw_response"), str):
                continue
            if r.get("provider") not in (None, inference_identity["provider"]):
                continue
            if r.get("model") not in (None, adapter.model_name):
                continue
            if r.get("checkpoint_revision") != inference_identity["checkpoint_revision"]:
                continue
            inference = r.get("inference")
            if isinstance(inference, dict):
                if inference.get("provider") != inference_identity["provider"]:
                    continue
                if inference.get("model") != adapter.model_name:
                    continue
                if (
                    inference.get("checkpoint_revision")
                    != inference_identity["checkpoint_revision"]
                ):
                    continue
                if inference.get("temperature") != 0.0:
                    continue
                if inference.get("top_p") != 1.0:
                    continue
                if inference.get("max_tokens") != max_tokens:
                    continue
            if r.get("strict_parsing") not in (None, strict_parsing):
                continue
            completed_ids.add(str(r["id"]))

        pending_items = [item for item in items if item.id not in completed_ids]

        mode = "a" if resume and jsonl_path.exists() else "w"
        if mode == "w":
            jsonl_path.unlink(missing_ok=True)
        elif jsonl_path.stat().st_size > 0:
            with jsonl_path.open("rb+") as bf:
                bf.seek(-1, 2)
                if bf.read(1) != b"\n":
                    bf.write(b"\n")
        with jsonl_path.open(mode, encoding="utf-8") as f:
            for item in tqdm(pending_items, desc=f"Eval {adapter.model_name}", unit="q"):
                current_run_ids.add(str(item.id))
                attempts = 1
                try:
                    resp, attempts = call_with_retry(
                        adapter,
                        item,
                        max_retries=max_retries,
                        base_delay=base_delay,
                        max_tokens=max_tokens,
                        sleep_fn=sleep_fn,
                    )
                    parsed = evaluate_response(
                        resp.text,
                        item.question_type,
                        item.answer,
                        item.options,
                        item.id,
                        strict_parsing=strict_parsing,
                        random_seed=random_seed,
                    )
                    record = {
                        "id": item.id,
                        "provider": inference_identity["provider"],
                        "model": adapter.model_name,
                        "checkpoint_revision": inference_identity["checkpoint_revision"],
                        "inference": inference_identity,
                        "subject": item.subject,
                        "discipline": item.discipline,
                        "question_type": item.question_type,
                        "gold_answer": item.answer,
                        "predicted_answer": parsed.predicted_answer,
                        "is_correct": parsed.is_correct,
                        "parse_failed": parsed.parse_failed,
                        "is_fallback": parsed.is_fallback,
                        "strict_parsing": strict_parsing,
                        "random_seed": random_seed,
                        "status": "success",
                        "attempts": attempts,
                        "raw_response": resp.raw_text if resp.raw_text is not None else resp.text,
                        "input_tokens": resp.input_tokens,
                        "output_tokens": resp.output_tokens,
                        "error": None,
                    }
                    if resp.raw_text is not None:
                        record["normalized_response"] = resp.text
                except RunWideInitializationError:
                    raise
                except Exception as exc:
                    attempts = getattr(exc, "attempts", attempts)
                    record = {
                        "id": item.id,
                        "provider": inference_identity["provider"],
                        "model": adapter.model_name,
                        "checkpoint_revision": inference_identity["checkpoint_revision"],
                        "inference": inference_identity,
                        "subject": item.subject,
                        "discipline": item.discipline,
                        "question_type": item.question_type,
                        "gold_answer": item.answer,
                        "predicted_answer": None,
                        "is_correct": False,
                        "parse_failed": False,
                        "is_fallback": False,
                        "status": "api_error",
                        "attempts": attempts,
                        "raw_response": "",
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "error": str(exc),
                    }

                f.write(json.dumps(record, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())

        all_records = load_jsonl_records(jsonl_path)
        item_by_id = {item.id: item for item in items}
        scoped_records: list[dict[str, Any]] = []
        for r in all_records:
            rid = str(r["id"])
            if rid in current_run_ids:
                item = item_by_id.get(rid)
                if item is not None:
                    scoped_records.append(r)
                continue
            if r.get("model") not in (None, adapter.model_name):
                continue
            if r.get("provider") not in (None, inference_identity["provider"]):
                continue
            if r.get("checkpoint_revision") != inference_identity["checkpoint_revision"]:
                continue
            inference = r.get("inference")
            if isinstance(inference, dict):
                if inference != inference_identity:
                    continue
            if r.get("strict_parsing") not in (None, strict_parsing):
                continue
            item = item_by_id.get(rid)
            if item is None:
                continue
            if r.get("status") == "success" and isinstance(r.get("raw_response"), str):
                response_text = r.get("normalized_response", r["raw_response"])
                if not isinstance(response_text, str):
                    response_text = r["raw_response"]
                reparsed = evaluate_response(
                    response_text,
                    item.question_type,
                    item.answer,
                    item.options,
                    item.id,
                    strict_parsing=strict_parsing,
                    random_seed=random_seed,
                )
                r = {
                    **r,
                    "gold_answer": item.answer,
                    "predicted_answer": reparsed.predicted_answer,
                    "is_correct": reparsed.is_correct,
                    "parse_failed": reparsed.parse_failed,
                    "is_fallback": reparsed.is_fallback,
                    "strict_parsing": strict_parsing,
                    "random_seed": random_seed,
                }
            scoped_records.append(r)

        metrics = compute_metrics(scoped_records)
        summary = {
            "model": adapter.model_name,
            "provider": inference_identity["provider"],
            "checkpoint_revision": inference_identity["checkpoint_revision"],
            "inference": inference_identity,
            "split": split,
            "strict_parsing": strict_parsing,
            "random_seed": random_seed,
            "results_jsonl": str(jsonl_path),
            "metrics": metrics,
        }
        tmp_summary = summary_path.with_suffix(summary_path.suffix + ".tmp")
        tmp_summary.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        tmp_summary.replace(summary_path)
        return summary
