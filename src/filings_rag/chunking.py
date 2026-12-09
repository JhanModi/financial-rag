"""Split filing text into chunks for embedding.

Three strategies, chosen by `chunker` in config.py, so the eval can measure each one:

  fixed      Character windows of `size`, each overlapping the previous one by `overlap`. The
             textbook baseline. A window ends wherever it ends: mid-sentence, mid-word or in
             the middle of a table row.
  sentences  Packs whole sentences and whole table rows into chunks of up to `size`, so
             neither is ever cut. Each chunk starts by repeating at least `overlap` characters
             of whole sentences from the end of the previous one.
  sections   The same as sentences, but inside each 10-K section, so a chunk never mixes two
             Items. Each chunk's `section` is set ("Item 7"), for metadata filters and for
             section evidence in the eval.

Why the overlap matters: the eval counts a retrieved chunk as a hit when it contains a gold
quote. A quote that straddles a chunk boundary is still whole in the next chunk, as long as it
is shorter than the overlap.
"""

from __future__ import annotations

import json
import re
import textwrap
from pathlib import Path

from filings_rag.ingest.parse import split_sections
from filings_rag.schema import Chunk, Filing

CHUNKERS = ("fixed", "sentences", "sections")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"(\u201c$\d])")


def chunk_filing(
    filing: Filing, text: str, size: int, overlap: int, strategy: str = "sections"
) -> list[Chunk]:
    if strategy == "fixed":
        pieces = [(None, window) for window in fixed_windows(text, size, overlap)]
    elif strategy == "sentences":
        pieces = [(None, chunk) for chunk in pack_sentences(text, size, overlap)]
    elif strategy == "sections":
        pieces = [
            (section, chunk)
            for section, body in split_sections(text)
            for chunk in pack_sentences(body, size, overlap)
        ]
    else:
        raise ValueError(f"Unknown chunker {strategy!r}. Choose one of: {', '.join(CHUNKERS)}")
    return [
        Chunk(
            id=f"{filing.ticker}_{filing.fiscal_year}_{i:05d}",
            ticker=filing.ticker,
            fiscal_year=filing.fiscal_year,
            text=chunk_text,
            section=section,
        )
        for i, (section, chunk_text) in enumerate(pieces)
    ]


def fixed_windows(text: str, size: int, overlap: int) -> list[str]:
    """Windows of `size` characters, starting every `size - overlap` characters."""
    _check(size, overlap)
    windows, start = [], 0
    while text:
        windows.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += size - overlap
    return windows


def pack_sentences(text: str, size: int, overlap: int) -> list[str]:
    """Pack whole sentences and table rows into chunks of at most `size` characters.

    Each new chunk starts with the last sentences of the previous one: at least `overlap`
    characters of them, but never more than half a chunk.
    """
    _check(size, overlap)
    chunks: list[str] = []
    current: list[_Unit] = []
    for unit in _units(text, size):
        if current and _length([*current, unit]) > size:
            chunks.append(_join(current))
            current = _tail(current, overlap, size // 2)
            while current and _length([*current, unit]) > size:
                current.pop(0)
        current.append(unit)
    if current:
        chunks.append(_join(current))
    return chunks


def _check(size: int, overlap: int) -> None:
    if not 0 <= overlap < size:
        raise ValueError(f"overlap must be at least 0 and less than size, got {overlap}/{size}")


_Unit = tuple[str, str]  # (text, the separator that goes before it: "\n" or " ")


def _units(text: str, size: int):
    """The pieces chunks are built from: sentences of prose, and whole table rows. Anything
    still longer than a chunk (rare) is cut between words."""
    for line in text.split("\n"):
        if not line.strip():
            continue
        sentences = [line] if " | " in line else _SENTENCE_END.split(line)
        parts = [
            part
            for sentence in sentences
            for part in (
                [sentence]
                if len(sentence) <= size
                else textwrap.wrap(sentence, size, break_on_hyphens=False)
            )
        ]
        for k, part in enumerate(parts):
            yield part, "\n" if k == 0 else " "  # sentences of one paragraph rejoin with spaces


def _length(units: list[_Unit]) -> int:
    return sum(len(text) for text, _ in units) + len(units) - 1


def _join(units: list[_Unit]) -> str:
    return units[0][0] + "".join(separator + text for text, separator in units[1:])


def _tail(units: list[_Unit], overlap: int, limit: int) -> list[_Unit]:
    """Whole units from the end: at least `overlap` characters, at most `limit`."""
    if not overlap:
        return []
    tail: list[_Unit] = []
    for unit in reversed(units):
        tail.insert(0, unit)
        if _length(tail) >= overlap:
            break
    while tail and _length(tail) > limit:
        tail.pop(0)
    return tail


def save_chunks(chunks: list[Chunk], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    """All chunks from the last build. Useful later for BM25, which needs the whole corpus."""
    with path.open(encoding="utf-8") as f:
        return [Chunk.from_dict(json.loads(line)) for line in f if line.strip()]
