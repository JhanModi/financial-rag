import csv
import json

import pytest

from filings_rag.config import get_settings
from filings_rag.evaluation.judge import Verdict
from filings_rag.evaluation.report import markdown_table
from filings_rag.evaluation.runner import (
    append_experiment,
    attach_hand_grades,
    evaluate_one,
    grade_rows,
    grade_run,
    summarize,
    summarize_by_type,
    write_run_file,
)
from filings_rag.llm import LLMError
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


def test_answers_from_the_facts_are_left_out_of_retrieval_metrics():
    from_facts = row("table", correct=True) | {"route": "financial_data"}
    s = summarize([*ROWS, from_facts], k=5)
    assert s["hit_at_k"] == pytest.approx(2 / 3)  # unchanged: retrieval didn't answer it
    assert s["evidence_recall"] == pytest.approx(0.5)
    assert (s["answer_accuracy"], s["graded"]) == (pytest.approx(2 / 3), 3)  # but it's graded


def test_evaluate_one_records_the_agents_route_and_steps():
    answer = Answer("Inventories were $38,325 million.", unchecked_figures=[])
    steps = [{"tool": "run_sql", "arguments": {"query": "SELECT 1"}, "result": {"rows": [[1]]}}]
    result = PipelineResult("q", [], answer, 5.0, 900.0, route="financial_data", steps=steps)
    r = evaluate_one(FakePipeline(result), QUESTION)
    assert r["route"] == "financial_data"
    assert (r["first_relevant_rank"], r["evidence_recall"]) == (None, None)
    assert r["steps"] == steps and r["unchecked_figures"] == []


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


# --- grading with the judge --------------------------------------------------------------------


class FakeJudge:
    model = "fake-judge"

    def __init__(self, correct=True, exc=None):
        self.correct, self.exc, self.calls = correct, exc, []

    def grade(self, question, reference, answer, refused=False):
        self.calls.append((question, reference, answer, refused))
        if self.exc:
            raise self.exc
        return Verdict(self.correct and not refused, "because")


def answered(text="Data Center [1]", refused=False):
    chunk = Chunk("NVDA_2025_00002", "NVDA", 2025, "Data Center revenue grew.")
    chunks = [RetrievedChunk(chunk, 1.0)]
    return PipelineResult("What grew?", chunks, Answer(text, refused=refused), 10.0, 990.0)


def test_grade_rows_grades_answerable_rows_with_the_judge():
    judge = FakeJudge(correct=True)
    rows = [evaluate_one(FakePipeline(answered()), QUESTION)]
    assert (rows[0]["correct"], rows[0]["judge_reason"]) == (None, None)  # not graded yet
    grade_rows(judge, rows)
    assert (rows[0]["correct"], rows[0]["judge_reason"]) == (True, "because")
    assert judge.calls == [("What grew?", "Data Center revenue", "Data Center [1]", False)]


def test_grade_rows_skips_unanswerable_questions_and_errors():
    question = EvalQuestion("q2", "Tesla?", "unanswerable", answer=None, evidence=[])
    rows = [
        evaluate_one(FakePipeline(answered("Not in the filings.", refused=True)), question),
        evaluate_one(FakePipeline(exc=TimeoutError("slow")), QUESTION),
    ]
    judge = FakeJudge()
    grade_rows(judge, rows)
    assert rows[0]["correct"] is True  # refusing is right
    assert judge.calls == []


def test_a_failed_grade_leaves_the_answer_ungraded():
    rows = [evaluate_one(FakePipeline(answered()), QUESTION)]
    grade_rows(FakeJudge(exc=LLMError("Ollama is down")), rows)
    assert rows[0]["error"] is None
    assert rows[0]["correct"] is None
    assert rows[0]["judge_reason"] == "judge failed: Ollama is down"


def test_hand_grades_sit_beside_the_judges_verdict():
    rows = [
        evaluate_one(FakePipeline(answered()), QUESTION),
        evaluate_one(FakePipeline(answered("Gaming [1]")), QUESTION),
        evaluate_one(FakePipeline(answered("No.", refused=True)), QUESTION),
    ]
    attach_hand_grades(rows, [{"id": "q1", "answer": "Data Center [1]", "correct": True}])
    # labelled, never labelled, and a refusal (wrong by rule, so no label needed)
    assert [r["hand_correct"] for r in rows] == [True, None, False]
    s = summarize(rows, k=5)
    assert (s["hand_accuracy"], s["hand_graded"]) == (0.5, 2)


def test_grade_run_rewrites_the_run_file_and_its_csv_row(tmp_path, monkeypatch, capsys):
    settings = get_settings(root=tmp_path)
    settings.judge_labels_path.parent.mkdir(parents=True)
    label = {"id": "q1", "question": "What grew?", "reference": "Data Center revenue",
             "answer": "Data Center [1]", "correct": False}  # fmt: skip
    settings.judge_labels_path.write_text(json.dumps(label) + "\n", encoding="utf-8")
    rows = [
        evaluate_one(FakePipeline(answered()), QUESTION),  # ungraded, as before the judge
        evaluate_one(FakePipeline(answered("No.", refused=True)), QUESTION),
    ]
    summary = summarize(rows, k=5)
    config = {"top_k": 5}
    run_path = write_run_file(
        settings.results_dir / "runs", "20261210-120000", "old", "dev", "", config, summary,
        summarize_by_type(rows, 5), rows,
    )  # fmt: skip
    csv_path = settings.results_dir / "experiments.csv"
    append_experiment(csv_path, "20261210-120000", "old", "dev", "", summary, config)
    append_experiment(csv_path, "20261210-130000", "other", "dev", "", summary, config)
    monkeypatch.setattr("filings_rag.evaluation.runner.Judge", lambda s: FakeJudge(correct=True))

    new = grade_run(settings, run_path)

    assert (new["answer_accuracy"], new["graded"]) == (0.5, 2)  # the refusal counts as wrong
    record = json.loads(run_path.read_text(encoding="utf-8"))
    assert [row["correct"] for row in record["rows"]] == [True, False]
    assert [row["hand_correct"] for row in record["rows"]] == [False, False]
    assert (new["hand_accuracy"], new["hand_graded"]) == (0.0, 2)
    assert "judge says correct, hand grade says wrong: q1" in capsys.readouterr().out
    assert record["graded_by"] == "fake-judge"
    assert record["by_type"]["fact"]["answer_accuracy"] == 0.5
    with csv_path.open(newline="", encoding="utf-8") as f:
        csv_rows = list(csv.DictReader(f))
    assert [
        (r["run"], r["answer_accuracy"], r["graded"], r["hand_accuracy"]) for r in csv_rows
    ] == [
        ("old", "0.5", "2", "0.0"),
        ("other", "", "0", ""),
    ]


def test_rerun_errors_runs_only_the_failed_questions(tmp_path, monkeypatch):
    from filings_rag.evaluation.runner import rerun_errors

    settings = get_settings(root=tmp_path)
    settings.eval_path.parent.mkdir(parents=True)
    evidence = [{"ticker": "NVDA", "fiscal_year": 2025, "quote": "Data Center"}]
    record = {"id": "q1", "type": "fact", "question": "What grew?", "answer": "Data Center",
              "evidence": evidence}  # fmt: skip
    settings.eval_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    rows = [evaluate_one(FakePipeline(exc=RuntimeError("429 rate limited")), QUESTION)]
    summary = summarize(rows, k=5)
    run_path = write_run_file(
        settings.results_dir / "runs", "20261218-120000", "agent", "dev", "",
        settings.snapshot(), summary, summarize_by_type(rows, 5), rows,
    )  # fmt: skip
    csv_path = settings.results_dir / "experiments.csv"
    append_experiment(csv_path, "20261218-120000", "agent", "dev", "", summary, settings.snapshot())
    monkeypatch.setattr("filings_rag.agent.load_answerer", lambda s: FakePipeline(answered()))
    monkeypatch.setattr("filings_rag.evaluation.runner.Judge", lambda s: FakeJudge(correct=True))

    new = rerun_errors(settings, run_path)

    assert (new["errors"], new["answer_accuracy"]) == (0, 1.0)
    with csv_path.open(encoding="utf-8") as f:
        [csv_row] = list(csv.DictReader(f))
    assert (csv_row["errors"], csv_row["answer_accuracy"]) == ("0", "1.0")
    with pytest.raises(SystemExit, match="differ"):
        rerun_errors(get_settings(root=tmp_path, top_k=9), run_path)
