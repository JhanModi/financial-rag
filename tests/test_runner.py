import pytest

from filings_rag.evaluation.report import markdown_table
from filings_rag.evaluation.runner import append_experiment, evaluate_one, summarize
from filings_rag.pipeline import PipelineResult
from filings_rag.schema import Answer, Chunk, EvalQuestion, Evidence, RetrievedChunk


def row(qtype, rank=None, recall=None, refused=False, correct=None, latency=100, error=None):
    if error:
        return {"type": qtype, "error": error}
    return {
        "type": qtype,
        "error": None,
        "first_relevant_rank": rank,
        "evidence_recall": recall,
        "refused": refused,
        "correct": correct,
        "latency_ms": latency,
        "input_tokens": 1000,
        "output_tokens": 200,
    }


ROWS = [
    row("fact", rank=1, recall=1.0, correct=True, latency=100),
    row("comparison", rank=3, recall=0.5, correct=False, latency=300),
    row("table", rank=None, recall=0.0, refused=True, latency=200),
    row("unanswerable", refused=True, correct=True, latency=50),
    row("fact", error="RateLimitError: slow down"),
]


def test_summarize_separates_answerable_and_unanswerable():
    s = summarize(ROWS, k=5)
    assert (s["n"], s["errors"]) == (5, 1)
    assert s["hit_at_k"] == pytest.approx(2 / 3)
    assert s["mrr"] == pytest.approx((1 + 1 / 3 + 0) / 3)
    assert s["evidence_recall"] == pytest.approx(0.5)
    assert s["answer_accuracy"] == 0.5
    assert s["graded"] == 2
    assert s["correct_refusal_rate"] == 1.0
    assert s["false_refusal_rate"] == pytest.approx(1 / 3)
    assert s["p50_latency_ms"] == 100


def test_summarize_handles_types_with_only_errors():
    s = summarize([row("fact", error="boom")], k=5)
    assert s["errors"] == 1
    assert s["hit_at_k"] is None
    assert s["p50_latency_ms"] is None


class FakePipeline:
    def __init__(self, result=None, exc=None):
        self.result, self.exc = result, exc

    def run(self, question):
        if self.exc:
            raise self.exc
        return self.result


QUESTION = EvalQuestion(
    id="q1",
    question="What grew?",
    type="fact",
    answer="Data Center revenue",
    evidence=[Evidence("NVDA", 2025, quote="data center revenue grew")],
)


def test_evaluate_one_scores_retrieval():
    chunks = [
        RetrievedChunk(Chunk("NVDA_2025_00001", "NVDA", 2025, "Gaming was flat."), 0.9),
        RetrievedChunk(Chunk("NVDA_2025_00002", "NVDA", 2025, "Data Center revenue grew."), 0.8),
    ]
    result = PipelineResult(
        "What grew?", chunks, Answer("Data Center [2]", ["NVDA_2025_00002"]), 10.0, 990.0
    )
    r = evaluate_one(FakePipeline(result), QUESTION)
    assert r["error"] is None
    assert r["first_relevant_rank"] == 2
    assert r["evidence_recall"] == 1.0
    assert r["latency_ms"] == 1000
    assert r["retrieval_ms"] == 10.0
    assert r["failure_type"] is None


def test_evaluate_one_records_errors_but_reraises_unbuilt_code():
    r = evaluate_one(FakePipeline(exc=TimeoutError("slow")), QUESTION)
    assert r["error"] == "TimeoutError: slow"
    with pytest.raises(NotImplementedError):
        evaluate_one(FakePipeline(exc=NotImplementedError("todo")), QUESTION)


def test_experiments_csv_round_trips_to_markdown(tmp_path):
    csv_path = tmp_path / "experiments.csv"
    assert "No experiments yet" in markdown_table(csv_path)
    summary = summarize(ROWS, k=5)
    append_experiment(
        csv_path, "20261208-120000", "baseline", "dev", "a | b", summary, {"top_k": 5}
    )
    append_experiment(csv_path, "20261208-130000", "hybrid", "dev", "", summary, {"top_k": 8})
    lines = markdown_table(csv_path).splitlines()
    assert len(lines) == 4  # header, divider, two runs
    assert lines[2].startswith("| baseline | dev | 5 | 5 | 67% | 0.44 | 50% | 50% | 100% | 33% |")
    assert "a \\| b" in lines[2]
    assert "| hybrid | dev | 5 | 8 |" in lines[3]
