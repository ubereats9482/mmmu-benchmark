"""Unified prompt construction and interleaved multi-image alignment."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Union

from PIL import Image

from mmmu_benchmark.dataset import MMMUItem

IMAGE_TAG_RE = re.compile(r"(<image\s*\d+>)", re.IGNORECASE)
IMAGE_NUM_RE = re.compile(r"<image\s*(\d+)>", re.IGNORECASE)

MCQ_SUFFIX = (
    "\n\nPlease think step by step, and put your final answer option letter "
    r"inside \boxed{X} (for example, \boxed{A})."
)
OPEN_SUFFIX = (
    "\n\nPlease think step by step, and put your final answer "
    r"inside \boxed{...}."
)


@dataclass
class TextPart:
    text: str


@dataclass
class ImagePart:
    index: int  # 1-based index matching image_1..image_7
    image: Image.Image


PromptPart = Union[TextPart, ImagePart]


def format_options(options: list[str]) -> str:
    """Format options as (A) ..., (B) ..., etc."""
    lines = []
    for idx, opt in enumerate(options):
        letter = chr(ord("A") + idx)
        lines.append(f"({letter}) {opt}")
    return "\n".join(lines)


def build_prompt_text(item: MMMUItem) -> str:
    """Build the unified core text prompt for an MMMU item."""
    parts = [item.question.strip()]
    if item.question_type == "multiple-choice" and item.options:
        parts.append("\nOptions:\n" + format_options(item.options))
        parts.append(MCQ_SUFFIX)
    else:
        parts.append(OPEN_SUFFIX)
    return "\n".join(parts)


def build_prompt_parts(item: MMMUItem) -> list[PromptPart]:
    """Build interleaved text and image parts preserving image_1..image_7 order."""
    full_text = build_prompt_text(item)
    segments = IMAGE_TAG_RE.split(full_text)

    parts: list[PromptPart] = []
    used_indices: set[int] = set()

    for seg in segments:
        if not seg:
            continue
        match = IMAGE_NUM_RE.fullmatch(seg.strip())
        if match:
            img_idx = int(match.group(1))
            if 1 <= img_idx <= len(item.images):
                parts.append(ImagePart(index=img_idx, image=item.images[img_idx - 1]))
                used_indices.add(img_idx)
            else:
                parts.append(TextPart(text=seg))
        else:
            parts.append(TextPart(text=seg))

    # Append any unreferenced images at the end in strict image_1..image_7 order
    unreferenced = [
        ImagePart(index=idx, image=img)
        for idx, img in enumerate(item.images, start=1)
        if idx not in used_indices
    ]
    if unreferenced:
        parts = unreferenced + parts if not parts else parts + unreferenced

    return parts
