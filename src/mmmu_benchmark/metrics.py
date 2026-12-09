"""Dual-track accuracy metrics and micro-average discipline/subject aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from mmmu_benchmark.dataset import ALL_SUBJECTS, DISCIPLINE_TO_SUBJECTS


def deduplicate_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate records by question id, keeping the latest record."""
    latest_by_id: dict[str, dict[str, Any]] = {}
    for rec in records:
        q_id = str(rec["id"])
        latest_by_id[q_id] = rec
    return list(latest_by_id.values())


def _compute_bucket_stats(bucket: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute micro-average metrics for a bucket of deduplicated records."""
    n_total = len(bucket)
    if n_total == 0:
        return {
            "n_total": 0,
            "n_correct": 0,
            "n_strict_correct": 0,
            "parse_failure_count": 0,
            "api_error_count": 0,
            "acc_official": 0.0,
            "acc_strict": 0.0,
            "rate_parse_fail": 0.0,
        }

    n_correct = sum(1 for r in bucket if r.get("is_correct"))
    n_strict_correct = sum(
        1 for r in bucket if r.get("is_correct") and not r.get("parse_failed")
    )
    parse_failure_count = sum(1 for r in bucket if r.get("parse_failed"))
    api_error_count = sum(1 for r in bucket if r.get("status") == "api_error")

    return {
        "n_total": n_total,
        "n_correct": n_correct,
        "n_strict_correct": n_strict_correct,
        "parse_failure_count": parse_failure_count,
        "api_error_count": api_error_count,
        "acc_official": round(n_correct / n_total, 6),
        "acc_strict": round(n_strict_correct / n_total, 6),
        "rate_parse_fail": round(parse_failure_count / n_total, 6),
    }


def compute_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute overall, discipline, and 30-subject micro-average metrics."""
    deduped = deduplicate_records(records)

    by_subject: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_discipline: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in deduped:
        by_subject[str(rec.get("subject", "Unknown"))].append(rec)
        by_discipline[str(rec.get("discipline", "Unknown"))].append(rec)

    overall = _compute_bucket_stats(deduped)

    disciplines: dict[str, Any] = {}
    for disc in DISCIPLINE_TO_SUBJECTS:
        disciplines[disc] = _compute_bucket_stats(by_discipline.get(disc, []))

    subject_breakdown: dict[str, Any] = {}
    for subj in ALL_SUBJECTS:
        subject_breakdown[subj] = _compute_bucket_stats(by_subject.get(subj, []))
    # Include any extra subjects if present
    for subj, recs in by_subject.items():
        if subj not in subject_breakdown:
            subject_breakdown[subj] = _compute_bucket_stats(recs)

    return {
        "overall": overall,
        "disciplines": disciplines,
        "subject_breakdown": subject_breakdown,
    }
