"""Dataset loading, subject/discipline mapping, and stratified sampling for MMMU."""

from __future__ import annotations

import ast
import random
from collections import defaultdict
from dataclasses import dataclass
from typing import Any

from PIL import Image

DISCIPLINE_TO_SUBJECTS: dict[str, list[str]] = {
    "Art & Design": ["Art", "Art_Theory", "Design", "Music"],
    "Business": ["Accounting", "Economics", "Finance", "Manage", "Marketing"],
    "Science": ["Biology", "Chemistry", "Geography", "Math", "Physics"],
    "Health & Medicine": [
        "Basic_Medical_Science",
        "Clinical_Medicine",
        "Diagnostics_and_Laboratory_Medicine",
        "Pharmacy",
        "Public_Health",
    ],
    "Humanities & Social Science": ["History", "Literature", "Sociology", "Psychology"],
    "Tech & Engineering": [
        "Agriculture",
        "Architecture_and_Engineering",
        "Computer_Science",
        "Electronics",
        "Energy_and_Power",
        "Materials",
        "Mechanical_Engineering",
    ],
}

SUBJECT_TO_DISCIPLINE: dict[str, str] = {
    subject: discipline
    for discipline, subjects in DISCIPLINE_TO_SUBJECTS.items()
    for subject in subjects
}

ALL_SUBJECTS: list[str] = list(SUBJECT_TO_DISCIPLINE.keys())


@dataclass
class MMMUItem:
    """Normalized representation of a single MMMU question."""

    id: str
    subject: str
    discipline: str
    question_type: str  # "multiple-choice" or "open"
    question: str
    options: list[str]
    answer: str | list[str]
    images: list[Image.Image]  # Ordered image_1 .. image_7 (non-None)


def parse_answer_field(raw_answer: Any) -> str | list[str]:
    """Parse MMMU answer field, decoding serialized alternative-answer lists."""
    if isinstance(raw_answer, list):
        return [str(a).strip() for a in raw_answer if str(a).strip()]
    text = str(raw_answer or "").strip()
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, list):
                items = [str(a).strip() for a in parsed if str(a).strip()]
                if items:
                    return items
        except (ValueError, SyntaxError):
            pass
    return text


def parse_options_field(raw_options: Any) -> list[str]:
    """Parse MMMU options field from stringified list or Python list."""
    if raw_options is None:
        return []
    if isinstance(raw_options, list):
        return [str(opt) for opt in raw_options]
    if isinstance(raw_options, str):
        stripped = raw_options.strip()
        if not stripped or stripped == "[]":
            return []
        try:
            parsed = ast.literal_eval(stripped)
            if isinstance(parsed, list):
                return [str(opt) for opt in parsed]
        except (ValueError, SyntaxError):
            pass
    return []


def extract_ordered_images(row: dict[str, Any]) -> list[Image.Image]:
    """Extract images strictly in image_1 .. image_7 order."""
    images: list[Image.Image] = []
    for idx in range(1, 8):
        img = row.get(f"image_{idx}")
        if img is not None:
            if isinstance(img, Image.Image):
                images.append(img.convert("RGB") if img.mode not in ("RGB", "RGBA") else img)
    return images


def normalize_row(row: dict[str, Any], subject: str) -> MMMUItem:
    """Convert a raw HuggingFace MMMU row into an MMMUItem."""
    options = parse_options_field(row.get("options"))
    q_type = str(row.get("question_type", "")).strip().lower()
    if q_type not in ("multiple-choice", "open"):
        q_type = "multiple-choice" if options else "open"

    return MMMUItem(
        id=str(row["id"]),
        subject=subject,
        discipline=SUBJECT_TO_DISCIPLINE.get(subject, "Unknown"),
        question_type=q_type,
        question=str(row.get("question", "")),
        options=options,
        answer=parse_answer_field(row.get("answer")),
        images=extract_ordered_images(row),
    )


def load_mmmu_dataset(
    split: str = "validation",
    subjects: list[str] | None = None,
) -> list[MMMUItem]:
    """Load MMMU dataset from HuggingFace across specified subjects."""
    from datasets import load_dataset

    target_subjects = subjects or ALL_SUBJECTS
    items: list[MMMUItem] = []
    for subject in target_subjects:
        data_file = f"hf://datasets/MMMU/MMMU/{subject}/{split}-*.parquet"
        ds = load_dataset("parquet", data_files={split: data_file}, split=split)
        for row in ds:
            items.append(normalize_row(row, subject))
    return items


def stratified_sample(
    items: list[MMMUItem],
    n: int = 60,
    seed: int = 42,
) -> list[MMMUItem]:
    """Deterministic stratified sampling across subjects, question types, and image counts."""
    if n >= len(items):
        return list(items)

    rng = random.Random(seed)
    by_subject: dict[str, list[MMMUItem]] = defaultdict(list)
    for item in items:
        by_subject[item.subject].append(item)

    selected: list[MMMUItem] = []
    subjects = sorted(by_subject.keys())
    per_subject_base = max(1, n // len(subjects)) if subjects else 0

    remaining_pool: list[MMMUItem] = []
    for subject in subjects:
        group = list(by_subject[subject])
        rng.shuffle(group)
        take = min(per_subject_base, len(group))
        # Stratify across available question types and image-count groups
        strata: dict[tuple[str, bool], list[MMMUItem]] = defaultdict(list)
        for item in group:
            strata[(item.question_type, len(item.images) > 1)].append(item)

        picked: list[MMMUItem] = []
        picked_ids: set[str] = set()
        for q_type in ("open", "multiple-choice"):
            if len(picked) >= take:
                break
            for is_multi in (True, False):
                bucket = strata.get((q_type, is_multi))
                if bucket:
                    chosen = bucket.pop(0)
                    picked.append(chosen)
                    picked_ids.add(chosen.id)
                    break
        for key in sorted(strata.keys()):
            if len(picked) >= take:
                break
            if strata[key]:
                chosen = strata[key].pop(0)
                picked.append(chosen)
                picked_ids.add(chosen.id)
        for item in group:
            if len(picked) >= take:
                break
            if item.id not in picked_ids:
                picked.append(item)
                picked_ids.add(item.id)

        selected.extend(picked)
        remaining_pool.extend(item for item in group if item.id not in picked_ids)

    if len(selected) > n:
        rng.shuffle(selected)
        return selected[:n]

    if len(selected) < n and remaining_pool:
        rng.shuffle(remaining_pool)
        selected.extend(remaining_pool[: n - len(selected)])

    return selected
