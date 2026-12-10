"""Retrieval and summary metrics. Pure functions, so they're easy to test."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Sequence

from filings_rag.schema import Chunk, Evidence

# Curly quotes and en/em dashes, written as escapes because they're hard to tell apart on screen.
_TYPOGRAPHY = str.maketrans(
    {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}
)


def normalize(text: str) -> str:
    """Lowercase and flatten SEC HTML quirks: non-breaking spaces, curly quotes, long dashes."""
    return flatten(text).lower()


def flatten(text: str) -> str:
    """normalize() without the lowercasing, for showing text to people."""
    text = unicodedata.normalize("NFKC", text).translate(_TYPOGRAPHY)
    return re.sub(r"\s+", " ", text).strip()


def is_relevant(chunk: Chunk, evidence: Evidence) -> bool:
    """Does this chunk contain this piece of gold evidence?

    Evidence is matched by quote (or section), never by chunk id, so the eval set keeps working
    when you change how documents are chunked.

    A quote matches in any of the company's filings, not just the year it was copied from: each
    10-K repeats the prior years' figures, so Apple's FY2025 10-K holds its FY2024 R&D figure
    too, and a chunk from either filing answers the question.
    """
    if chunk.ticker != evidence.ticker:
        return False
    if evidence.quote:
        return normalize(evidence.quote) in normalize(chunk.text)
    # Section-only evidence can match only once chunks carry sections.
    return (
        chunk.fiscal_year == evidence.fiscal_year
        and chunk.section is not None
        and evidence.section is not None
        and chunk.section.lower() == evidence.section.lower()
    )


def first_relevant_rank(chunks: Sequence[Chunk], evidence: Sequence[Evidence]) -> int | None:
    """1-based rank of the first chunk that matches any evidence item, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if any(is_relevant(chunk, item) for item in evidence):
            return rank
    return None


def evidence_recall(chunks: Sequence[Chunk], evidence: Sequence[Evidence]) -> float:
    """Share of evidence items found somewhere in `chunks`. Comparison questions need them all."""
    if not evidence:
        raise ValueError("evidence_recall needs at least one evidence item")
    found = sum(any(is_relevant(chunk, item) for chunk in chunks) for item in evidence)
    return found / len(evidence)


def hit_rate(ranks: Sequence[int | None], k: int) -> float | None:
    """Share of questions with a relevant chunk in the top k."""
    if not ranks:
        return None
    return sum(rank is not None and rank <= k for rank in ranks) / len(ranks)


def mrr(ranks: Sequence[int | None]) -> float | None:
    """Mean reciprocal rank: 1.0 if the right chunk always comes first, 0 if it never shows up."""
    if not ranks:
        return None
    return sum(1 / rank for rank in ranks if rank is not None) / len(ranks)


def mean(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


def percentile(values: Sequence[float], p: float) -> float | None:
    """Nearest-rank percentile, p from 0 to 100."""
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(p / 100 * len(ordered)) - 1)
    return ordered[index]
