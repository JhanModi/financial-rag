"""Data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class Filing:
    ticker: str
    fiscal_year: int
    form: str
    cik: int
    accession: str
    filing_date: str
    report_date: str
    url: str
    path: Path  # local copy of the filing's main HTML document


@dataclass
class Chunk:
    id: str  # stable and readable, e.g. "NVDA_2025_00042"
    ticker: str
    fiscal_year: int
    text: str
    section: str | None = None  # e.g. "Item 1A", once you add section-aware parsing

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Chunk:
        return cls(**data)


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float


@dataclass
class Answer:
    text: str
    cited_chunk_ids: list[str] = field(default_factory=list)
    refused: bool = False  # True when the system says the filings don't contain the answer
    input_tokens: int = 0
    output_tokens: int = 0
    dropped_citations: list[int] = field(default_factory=list)  # cited excerpts that don't exist
    # Agent answers from the facts: figures in the text that no query returned (agent.py)
    unchecked_figures: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Evidence:
    """Where the answer to an eval question lives in the filings."""

    ticker: str
    fiscal_year: int
    section: str | None = None
    quote: str | None = None  # a short phrase copied verbatim from the filing


QUESTION_TYPES = ("fact", "table", "comparison", "unanswerable")


@dataclass
class EvalQuestion:
    id: str
    question: str
    type: str  # one of QUESTION_TYPES
    answer: str | None  # reference answer; None for unanswerable questions
    evidence: list[Evidence]
    notes: str | None = None

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"
