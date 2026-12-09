"""Load the eval set and split it into dev and holdout."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from filings_rag.schema import QUESTION_TYPES, EvalQuestion, Evidence

SPLITS = ("dev", "holdout", "all")


def split_of(question_id: str, holdout_fraction: float) -> str:
    """Assign a question to dev or holdout from a hash of its id.

    Hashing, rather than shuffling, means a question never changes split when you add new ones.
    """
    digest = hashlib.sha256(question_id.encode("utf-8")).hexdigest()
    bucket = int(digest[:8], 16) / 0xFFFFFFFF
    return "holdout" if bucket < holdout_fraction else "dev"


def select_split(
    questions: list[EvalQuestion], split: str, holdout_fraction: float
) -> list[EvalQuestion]:
    if split == "all":
        return list(questions)
    return [q for q in questions if split_of(q.id, holdout_fraction) == split]


def load_questions(path: Path) -> list[EvalQuestion]:
    """Read a JSONL eval file, one question per line. Fails loudly on malformed questions."""
    questions: list[EvalQuestion] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                question = parse_question(json.loads(line))
            except (ValueError, TypeError) as exc:  # JSONDecodeError is a ValueError
                raise ValueError(f"{path.name} line {line_no}: {exc}") from exc
            if question.id in seen:
                raise ValueError(f"{path.name} line {line_no}: duplicate id {question.id!r}")
            seen.add(question.id)
            questions.append(question)
    return questions


def parse_question(record: dict) -> EvalQuestion:
    qid = record.get("id")
    if not qid:
        raise ValueError("missing 'id'")
    for key in ("question", "type"):
        if not record.get(key):
            raise ValueError(f"{qid}: missing '{key}'")
    qtype = record["type"]
    if qtype not in QUESTION_TYPES:
        raise ValueError(f"{qid}: 'type' must be one of {QUESTION_TYPES}, got {qtype!r}")

    try:
        evidence = [Evidence(**item) for item in record.get("evidence", [])]
    except TypeError as exc:
        raise ValueError(f"{qid}: bad evidence item ({exc})") from exc

    if qtype == "unanswerable":
        if evidence:
            raise ValueError(f"{qid}: unanswerable questions can't have evidence")
    else:
        if not record.get("answer"):
            raise ValueError(f"{qid}: answerable questions need an 'answer'")
        if not evidence:
            raise ValueError(f"{qid}: answerable questions need at least one evidence item")
        if any(not (item.quote or item.section) for item in evidence):
            raise ValueError(f"{qid}: each evidence item needs a 'quote' (best) or a 'section'")

    return EvalQuestion(
        id=qid,
        question=record["question"],
        type=qtype,
        answer=record.get("answer"),
        evidence=evidence,
        notes=record.get("notes"),
    )
