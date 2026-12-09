"""Answer parsing, thinking-tag stripping, dynamic MCQ fallback, and open-ended normalization."""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from fractions import Fraction

REASONING_TAG_RE = re.compile(
    r"<(think|thought|reasoning)>.*?</\1>",
    re.IGNORECASE | re.DOTALL,
)
UNTERMINATED_REASONING_TAG_RE = re.compile(
    r"<(think|thought|reasoning)>.*$",
    re.IGNORECASE | re.DOTALL,
)


@dataclass
class ParseResult:
    """Result of parsing a model response."""

    predicted_answer: str | None
    is_correct: bool
    parse_failed: bool
    is_fallback: bool
    stripped_response: str


def strip_reasoning_tags(text: str) -> str:
    """Remove <think>...</think> and unterminated reasoning blocks before extraction."""
    if not text:
        return ""
    cleaned = REASONING_TAG_RE.sub("", text)
    return UNTERMINATED_REASONING_TAG_RE.sub("", cleaned).strip()


def get_mcq_candidates(options: list[str]) -> list[str]:
    """Dynamically compute valid option letters O_i for a multiple-choice question."""
    return [chr(ord("A") + i) for i in range(len(options))]


def _extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last \\boxed{...} supporting nested braces."""
    marker = r"\boxed{"
    idx = text.rfind(marker)
    if idx == -1:
        return None
    start = idx + len(marker)
    depth = 1
    pos = start
    while pos < len(text) and depth > 0:
        if text[pos] == "{":
            depth += 1
        elif text[pos] == "}":
            depth -= 1
        pos += 1
    if depth == 0:
        return text[start : pos - 1].strip()
    return None


def extract_mcq_choice(text: str, candidates: list[str], options: list[str]) -> str | None:
    """Extract a valid option letter from candidates O_i using official-style rules."""
    if not text or not candidates:
        return None

    candidate_set = set(candidates)

    # 1. Check \boxed{...}
    boxed = _extract_last_boxed(text)
    if boxed:
        m = re.match(r"^\(?([A-Z])\)?(?:[\.\)\s]|$)", boxed.strip(), re.IGNORECASE)
        if m and m.group(1).upper() in candidate_set:
            return m.group(1).upper()

    # 2. Check explicit Answer: X / Final Answer: X patterns
    ans_matches = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*\(?([A-Z])\)?\b",
        text,
        re.IGNORECASE,
    )
    for match in reversed(ans_matches):
        if match.upper() in candidate_set:
            return match.upper()

    # 3. Check parenthesized (X) or standalone option line near the end
    tail = "\n".join(text.strip().splitlines()[-3:])
    paren_matches = re.findall(r"\(([A-Z])\)", tail, re.IGNORECASE)
    for match in reversed(paren_matches):
        if match.upper() in candidate_set:
            return match.upper()

    line_matches = re.findall(
        r"^\s*\(?([A-Z])\)?[\.\)]?\s*$",
        tail,
        re.MULTILINE | re.IGNORECASE,
    )
    for match in reversed(line_matches):
        if match.upper() in candidate_set:
            return match.upper()

    # 4. Full-option text match (select the option occurring last if multiple match)
    lowered = text.lower()
    best_letter: str | None = None
    best_pos = -1
    for letter, opt_text in zip(candidates, options):
        clean_opt = opt_text.strip().lower()
        if clean_opt and len(clean_opt) > 1:
            pos = lowered.rfind(clean_opt)
            if pos > best_pos:
                best_pos = pos
                best_letter = letter
    if best_letter is not None:
        return best_letter

    # 5. Standalone uppercase candidate letter bounded by whitespace or punctuation
    standalone_matches = re.findall(r"(?<![A-Za-z0-9])([A-Z])(?![A-Za-z0-9])", tail)
    for match in reversed(standalone_matches):
        if match in candidate_set and match != "I":
            return match

    return None


def _strip_latex_wrappers(text: str) -> str:
    """Clean common LaTeX wrappers for open-ended comparison."""
    s = text.strip()
    s = re.sub(r"^\$+|\$+$", "", s).strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\frac\{([^}]*)\}\{([^}]*)\}", r"\1/\2", s)
    s = s.replace(",", "").replace("%", "").strip()
    return s.rstrip(".").strip()


def _to_float(val: str) -> float | None:
    """Try converting string (including fractions) to float."""
    cleaned = _strip_latex_wrappers(val)
    try:
        return float(cleaned)
    except ValueError:
        pass
    if "/" in cleaned:
        try:
            return float(Fraction(cleaned))
        except (ValueError, ZeroDivisionError):
            pass
    return None


def normalize_open_answer(text: str) -> str:
    """Normalize an open-ended answer string."""
    return _strip_latex_wrappers(text).lower()


def extract_open_answer(text: str) -> str | None:
    """Extract open-ended answer from stripped model output."""
    if not text:
        return None
    boxed = _extract_last_boxed(text)
    if boxed:
        return boxed

    ans_match = re.findall(
        r"(?:final\s+answer|answer)\s*(?:is|:)\s*(.+)$",
        text,
        re.IGNORECASE | re.MULTILINE,
    )
    if ans_match:
        val = ans_match[-1].strip()
        if val:
            return val

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if lines:
        return lines[-1]
    return None


def _extract_numbers(text: str) -> list[str]:
    """Extract numeric tokens (commas, scientific, simple) matching MMMU eval_utils.py."""
    pattern_commas = r"-?\b\d{1,3}(?:,\d{3})+\b"
    pattern_scientific = r"-?\d+(?:\.\d+)?[eE][+-]?\d+"
    pattern_simple = r"-?(?:\d+\.\d+|\.\d+|\d+\b)(?![eE][+-]?\d+)(?![,\d])"
    return (
        re.findall(pattern_commas, text)
        + re.findall(pattern_scientific, text)
        + re.findall(pattern_simple, text)
    )


def _check_single_open_answer(pred: str, gold: str) -> bool:
    """Compare predicted open-ended answer against a single gold answer (MMMU eval_utils)."""
    pred_norm = normalize_open_answer(pred)
    gold_norm = normalize_open_answer(gold)
    if not pred_norm or not gold_norm:
        return False
    if pred_norm == gold_norm:
        return True

    gold_num = _to_float(gold)
    if gold_num is not None and math.isfinite(gold_num):
        gold_rounded = round(gold_num, 2)
        pred_num = _to_float(pred)
        if pred_num is not None and math.isfinite(pred_num):
            if round(pred_num, 2) == gold_rounded:
                return True
        for token in _extract_numbers(pred):
            tok_num = _to_float(token)
            if tok_num is not None and math.isfinite(tok_num) and round(tok_num, 2) == gold_rounded:
                return True
        return False

    # Official MMMU eval_open string containment semantics
    if len(gold_norm) == 1:
        padded_pred = f" {pred_norm} "
        return f" {gold_norm}" in padded_pred or f"{gold_norm} " in padded_pred
    return gold_norm in pred_norm


def check_open_answer(pred: str, gold: str | list[str]) -> bool:
    """Compare predicted open-ended answer against scalar or alternative gold answers."""
    gold_list = [gold] if isinstance(gold, str) else list(gold)
    return any(_check_single_open_answer(pred, str(g)) for g in gold_list)


def _is_mcq_correct(predicted: str, gold_answer: str | list[str]) -> bool:
    """Check MCQ prediction against scalar or list gold answer."""
    gold_list = [gold_answer] if isinstance(gold_answer, str) else list(gold_answer)
    return any(predicted == str(g).strip().upper() for g in gold_list)


def evaluate_response(
    raw_response: str,
    question_type: str,
    gold_answer: str | list[str],
    options: list[str],
    question_id: str,
    *,
    strict_parsing: bool = False,
    random_seed: int = 42,
) -> ParseResult:
    """Parse model response and determine correctness according to MMMU spec."""
    stripped = strip_reasoning_tags(raw_response)

    if question_type == "multiple-choice":
        candidates = get_mcq_candidates(options)
        extracted = extract_mcq_choice(stripped, candidates, options)
        if extracted is not None:
            return ParseResult(
                predicted_answer=extracted,
                is_correct=_is_mcq_correct(extracted, gold_answer),
                parse_failed=False,
                is_fallback=False,
                stripped_response=stripped,
            )

        # Parse failed on MCQ
        if strict_parsing or not candidates:
            return ParseResult(
                predicted_answer=None,
                is_correct=False,
                parse_failed=True,
                is_fallback=False,
                stripped_response=stripped,
            )

        # Seeded uniform random fallback from O_i
        rng = random.Random(f"{random_seed}:{question_id}")
        fallback_choice = rng.choice(candidates)
        return ParseResult(
            predicted_answer=fallback_choice,
            is_correct=_is_mcq_correct(fallback_choice, gold_answer),
            parse_failed=True,
            is_fallback=True,
            stripped_response=stripped,
        )

    # Open-ended: zero fallback regardless of strict_parsing
    extracted_open = extract_open_answer(stripped)
    if extracted_open is None or not extracted_open.strip():
        return ParseResult(
            predicted_answer=None,
            is_correct=False,
            parse_failed=True,
            is_fallback=False,
            stripped_response=stripped,
        )

    return ParseResult(
        predicted_answer=extracted_open,
        is_correct=check_open_answer(extracted_open, gold_answer),
        parse_failed=False,
        is_fallback=False,
        stripped_response=stripped,
    )
