"""Tools for writing the eval set: find exact quotes, and check every quote before trusting a score.

Each evidence quote should:
  - exist in the filing it names, in both parsers' text. The baseline runs on the basic parser,
    so a quote copied from structured table output ("Revenue | 2025: $281,724") never matches
    there. Quote the figure itself ("281,724").
  - sit inside at least one current chunk. A quote that crosses a chunk boundary matches
    nothing, so the question scores as a retrieval miss every time.
  - be distinctive. A quote found in dozens of chunks makes almost any retrieval look like a hit.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from filings_rag.chunking import load_chunks
from filings_rag.config import Settings
from filings_rag.evaluation.dataset import load_questions, split_of
from filings_rag.evaluation.metrics import flatten, normalize
from filings_rag.ingest.download import load_filings
from filings_rag.ingest.parse import PARSERS
from filings_rag.schema import Chunk, EvalQuestion, Evidence

TOO_COMMON = 10  # a quote in more of one company's chunks than this barely tests retrieval
# Table formatting that only the structured parser writes: cell separators and "2024: " labels.
STRUCTURED_ONLY = re.compile(r"\||\b(?:19|20)\d{2}: ")

Texts = dict[tuple[str, str, int], str]  # (parser, ticker, fiscal_year) -> normalized text


@dataclass(frozen=True)
class Finding:
    question_id: str
    level: str  # "error": the eval can't score it; "warning": it can, but maybe not as you meant
    message: str


@dataclass(frozen=True)
class Match:
    chunk: Chunk
    snippet: str


def find_in_chunks(
    phrase: str,
    chunks: list[Chunk],
    ticker: str | None = None,
    year: int | None = None,
    width: int = 90,
) -> list[Match]:
    """Chunks containing `phrase` (matched the way the eval matches quotes), with context."""
    target = normalize(phrase)
    if not target:
        raise ValueError("The phrase is empty.")
    matches = []
    for chunk in chunks:
        if (ticker and chunk.ticker != ticker.upper()) or (year and chunk.fiscal_year != year):
            continue
        text = flatten(chunk.text)
        at = text.lower().find(target)
        if at < 0:
            continue
        start, end = max(0, at - width), min(len(text), at + len(target) + width)
        snippet = ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")
        matches.append(Match(chunk, snippet))
    return matches


def check_questions(
    questions: list[EvalQuestion], texts: Texts, chunks: list[Chunk]
) -> list[Finding]:
    parsers = sorted({parser for parser, _, _ in texts})
    company_chunks: dict[str, list[tuple[Chunk, str]]] = {}
    for chunk in chunks:
        company_chunks.setdefault(chunk.ticker, []).append((chunk, normalize(chunk.text)))
    findings = []
    for question in questions:
        for evidence in question.evidence:
            if evidence.quote:  # section-only evidence has nothing to look up
                findings += _check_quote(
                    question.id, evidence, parsers, texts, company_chunks.get(evidence.ticker, [])
                )
    return findings


def _check_quote(
    qid: str,
    evidence: Evidence,
    parsers: list[str],
    texts: Texts,
    company_chunks: list[tuple[Chunk, str]],
) -> list[Finding]:
    quote = normalize(evidence.quote)
    filing = f"{evidence.ticker} FY{evidence.fiscal_year}"
    label = f'"{evidence.quote}"'
    if not any((parser, evidence.ticker, evidence.fiscal_year) in texts for parser in parsers):
        return [Finding(qid, "error", f"there is no {filing} filing in data/raw")]

    found_in = [
        p for p in parsers if quote in texts.get((p, evidence.ticker, evidence.fiscal_year), "")
    ]
    if not found_in:
        return [
            Finding(
                qid,
                "error",
                f"{label} isn't in the {filing} filing. Copy it again with `filings-rag find`.",
            )
        ]
    findings = []
    if len(found_in) < len(parsers):
        missing = ", ".join(p for p in parsers if p not in found_in)
        findings.append(
            Finding(
                qid,
                "warning",
                f"{label} is only in the {', '.join(found_in)} parser's text, not the {missing} "
                "one, so runs with that parser always miss it. Quote the figure or the plain "
                "words without table formatting.",
            )
        )

    matching = [chunk for chunk, text in company_chunks if quote in text]
    if not matching:
        findings.append(
            Finding(
                qid,
                "error",
                f"{label} is in the {filing} filing but in no chunk (it crosses a chunk "
                "boundary), so retrieval can never find it. Use a shorter quote.",
            )
        )
        return findings
    if len(matching) > TOO_COMMON:
        findings.append(
            Finding(
                qid,
                "warning",
                f"{label} is in {len(matching)} {evidence.ticker} chunks, so almost any "
                "retrieval counts as a hit. Pick something more distinctive.",
            )
        )
    if evidence.section:
        sections = {
            c.section for c in matching if c.section and c.fiscal_year == evidence.fiscal_year
        }
        if sections and evidence.section.lower() not in {s.lower() for s in sections}:
            findings.append(
                Finding(
                    qid,
                    "warning",
                    f"{label} is in {', '.join(sorted(sections))} of the {filing} filing, "
                    f"not {evidence.section}.",
                )
            )
    return findings


def summarize_questions(questions: list[EvalQuestion], holdout_fraction: float) -> list[str]:
    """How the eval set is spread across question types, companies, years and splits."""
    types = Counter(q.type for q in questions)
    companies = Counter(t for q in questions for t in {e.ticker for e in q.evidence})
    years = Counter(y for q in questions for y in {e.fiscal_year for e in q.evidence})
    splits = Counter(split_of(q.id, holdout_fraction) for q in questions)

    def row(counter: Counter) -> str:
        return " | ".join(f"{key} {count}" for key, count in sorted(counter.items())) or "-"

    return [
        f"types:      {row(types)}",
        f"companies:  {row(companies)}",
        f"years:      {row(years)}",
        f"splits:     {row(splits)}",
    ]


def load_texts(settings: Settings) -> Texts:
    """Every downloaded filing, parsed with both parsers and normalized."""
    texts: Texts = {}
    for filing in load_filings(settings.raw_dir):
        html = filing.path.read_bytes()
        for name, parse in PARSERS.items():
            texts[name, filing.ticker, filing.fiscal_year] = normalize(parse(html))
    return texts


def load_current_chunks(settings: Settings) -> list[Chunk]:
    if not settings.chunks_path.exists():
        raise SystemExit("No chunks yet. Run `filings-rag build-index` first.")
    return load_chunks(settings.chunks_path)


def run_check(settings: Settings, path: Path | None = None) -> bool:
    """Print every problem in the eval file and a summary. True if nothing blocks scoring."""
    path = path or settings.eval_path
    try:
        questions = load_questions(path)
    except FileNotFoundError:
        raise SystemExit(f"No eval file at {path}.") from None
    except ValueError as exc:
        print(f"Can't load the eval file: {exc}")
        return False
    if not questions:
        print(f"{path} has no questions yet. See data/eval/README.md for the format.")
        return False

    chunks = load_current_chunks(settings)
    print(f"Parsing the filings with both parsers to check {len(questions)} questions...")
    findings = check_questions(questions, load_texts(settings), chunks)
    for level, title in (("error", "Errors (these can't be scored)"), ("warning", "Warnings")):
        selected = [f for f in findings if f.level == level]
        if selected:
            print(f"\n{title}:")
            for finding in selected:
                print(f"  {finding.question_id}: {finding.message}")
    errors = sum(f.level == "error" for f in findings)
    warnings = len(findings) - errors
    print(
        f"\n{_count(len(questions), 'question')}, {_count(errors, 'error')}, "
        f"{_count(warnings, 'warning')}"
    )
    for line in summarize_questions(questions, settings.holdout_fraction):
        print(f"  {line}")
    return errors == 0


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" if n == 1 else f"{n} {noun}s"
