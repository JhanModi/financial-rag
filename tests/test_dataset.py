import json
from pathlib import Path

import pytest

from filings_rag.evaluation.dataset import load_questions, select_split, split_of

EXAMPLE_FILE = Path(__file__).resolve().parents[1] / "data" / "eval" / "questions.example.jsonl"


def write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")
    return path


def answerable(qid="q1", **overrides):
    record = {
        "id": qid,
        "type": "fact",
        "question": "What is X?",
        "answer": "X",
        "evidence": [{"ticker": "NVDA", "fiscal_year": 2025, "quote": "x is"}],
    }
    return {**record, **overrides}


def test_example_file_stays_valid():
    questions = load_questions(EXAMPLE_FILE)
    assert {q.type for q in questions} == {"fact", "table", "comparison", "unanswerable"}


def test_split_is_deterministic_and_close_to_fraction():
    ids = [f"q{i}" for i in range(2000)]
    first = [split_of(qid, 0.3) for qid in ids]
    assert first == [split_of(qid, 0.3) for qid in ids]
    assert 0.27 < first.count("holdout") / len(ids) < 0.33


def test_select_split_partitions_questions(tmp_path):
    path = write_jsonl(tmp_path / "q.jsonl", [answerable(f"q{i}") for i in range(50)])
    questions = load_questions(path)
    dev = select_split(questions, "dev", 0.3)
    holdout = select_split(questions, "holdout", 0.3)
    assert len(dev) + len(holdout) == 50
    assert not {q.id for q in dev} & {q.id for q in holdout}
    assert len(select_split(questions, "all", 0.3)) == 50


@pytest.mark.parametrize(
    "record, message",
    [
        (answerable(type="opinion"), "type"),
        (answerable(answer=None), "answer"),
        (answerable(evidence=[]), "evidence"),
        (answerable(evidence=[{"ticker": "NVDA", "fiscal_year": 2025}]), "quote"),
        (answerable(evidence=[{"ticker": "NVDA", "fiscal_year": 2025, "page": 3}]), "evidence"),
        (answerable(type="unanswerable"), "can't have evidence"),
    ],
)
def test_rejects_malformed_questions(tmp_path, record, message):
    path = write_jsonl(tmp_path / "q.jsonl", [record])
    with pytest.raises(ValueError, match=message):
        load_questions(path)


def test_rejects_duplicate_ids(tmp_path):
    path = write_jsonl(tmp_path / "q.jsonl", [answerable("same"), answerable("same")])
    with pytest.raises(ValueError, match="duplicate"):
        load_questions(path)


def test_unanswerable_question_loads_without_evidence(tmp_path):
    record = {"id": "u1", "type": "unanswerable", "question": "Forecast for 2030?", "answer": None}
    [question] = load_questions(write_jsonl(tmp_path / "q.jsonl", [record]))
    assert not question.answerable
    assert question.evidence == []
