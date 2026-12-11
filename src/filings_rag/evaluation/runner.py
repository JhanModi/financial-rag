"""Run the eval set through the pipeline and record the results."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

from filings_rag.config import Settings
from filings_rag.evaluation.dataset import load_questions, select_split
from filings_rag.evaluation.judge import judge_answer
from filings_rag.evaluation.metrics import (
    evidence_recall,
    first_relevant_rank,
    hit_rate,
    mean,
    mrr,
    percentile,
)
from filings_rag.schema import EvalQuestion

# Tag each wrong answer by hand in the run file. The counts tell you what to fix next.
FAILURE_TYPES = ("parsing", "retrieval_miss", "ranking", "generation", "bad_label")

CSV_FIELDS = [
    "timestamp", "run", "split", "notes", "n", "errors",
    "hit_at_k", "mrr", "evidence_recall", "answer_accuracy", "graded",
    "correct_refusal_rate", "false_refusal_rate",
    "p50_latency_ms", "p95_latency_ms", "avg_input_tokens", "avg_output_tokens",
    "config",
]  # fmt: skip


def run_eval(
    settings: Settings, name: str, notes: str = "", split: str = "dev", limit: int | None = None
) -> dict:
    from filings_rag.pipeline import RagPipeline  # imported here so the metrics load without it

    if not settings.eval_path.exists():
        raise SystemExit(f"No eval file at {settings.eval_path}.")
    questions = select_split(load_questions(settings.eval_path), split, settings.holdout_fraction)
    questions = questions[:limit] if limit else questions
    if not questions:
        raise SystemExit(
            f"No {split} questions in {settings.eval_path}. "
            "Add some, following data/eval/questions.example.jsonl."
        )
    if split != "dev":
        print("Score the holdout once, at the end. Tuning against it makes the number meaningless.")

    pipeline = RagPipeline(settings)
    rows = []
    for i, question in enumerate(questions, start=1):
        row = evaluate_one(pipeline, question)
        rows.append(row)
        print(f"[{i}/{len(questions)}] {_row_status(row)}  {question.id}")

    summary = summarize(rows, settings.top_k)
    by_type = {t: summarize([r for r in rows if r["type"] == t], settings.top_k)
               for t in sorted({r["type"] for r in rows})}  # fmt: skip
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    config = settings.snapshot()
    run_path = write_run_file(
        settings.results_dir / "runs", stamp, name, split, notes, config, summary, by_type, rows
    )
    append_experiment(
        settings.results_dir / "experiments.csv", stamp, name, split, notes, summary, config
    )
    _print_summary(summary, by_type, run_path)
    return summary


def evaluate_one(pipeline, question: EvalQuestion) -> dict:
    row = {
        "id": question.id,
        "type": question.type,
        "question": question.question,
        "reference_answer": question.answer,
    }
    try:
        result = pipeline.run(question.question)
    except NotImplementedError:
        raise
    except Exception as exc:  # one failed API call shouldn't sink a 100-question run
        return {**row, "error": f"{type(exc).__name__}: {exc}"}

    chunks = [retrieved.chunk for retrieved in result.retrieved]
    answer = result.answer
    if question.answerable:
        rank = first_relevant_rank(chunks, question.evidence)
        recall = evidence_recall(chunks, question.evidence)
        correct = judge_answer(question, answer)
    else:
        rank = recall = None
        correct = answer.refused  # for unanswerable questions, refusing is the right answer
    return {
        **row,
        "error": None,
        "answer": answer.text,
        "refused": answer.refused,
        "correct": correct,
        "first_relevant_rank": rank,
        "evidence_recall": recall,
        "retrieved": [chunk.id for chunk in chunks],
        "cited": answer.cited_chunk_ids,
        "dropped_citations": answer.dropped_citations,  # excerpt numbers the model invented
        "latency_ms": round(result.total_ms),
        "retrieval_ms": round(result.retrieval_ms, 1),  # search alone, without the model call
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "failure_type": None,  # fill in by hand for wrong answers: one of FAILURE_TYPES
    }


def summarize(rows: list[dict], k: int) -> dict:
    done = [r for r in rows if r.get("error") is None]
    answerable = [r for r in done if r["type"] != "unanswerable"]
    unanswerable = [r for r in done if r["type"] == "unanswerable"]
    ranks = [r["first_relevant_rank"] for r in answerable]
    graded = [r["correct"] for r in answerable if r["correct"] is not None]
    latencies = [r["latency_ms"] for r in done]
    return {
        "n": len(rows),
        "errors": len(rows) - len(done),
        "hit_at_k": hit_rate(ranks, k),
        "mrr": mrr(ranks),
        "evidence_recall": mean([r["evidence_recall"] for r in answerable]),
        "answer_accuracy": mean(graded),
        "graded": len(graded),
        "correct_refusal_rate": mean([r["refused"] for r in unanswerable]),
        "false_refusal_rate": mean([r["refused"] for r in answerable]),
        "p50_latency_ms": percentile(latencies, 50),
        "p95_latency_ms": percentile(latencies, 95),
        "avg_input_tokens": mean([r["input_tokens"] for r in done]),
        "avg_output_tokens": mean([r["output_tokens"] for r in done]),
    }


def write_run_file(
    runs_dir: Path,
    stamp: str,
    name: str,
    split: str,
    notes: str,
    config: dict,
    summary: dict,
    by_type: dict,
    rows: list[dict],
) -> Path:
    runs_dir.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-") or "run"
    path = runs_dir / f"{stamp}_{slug}.json"
    record = {
        "run": name,
        "timestamp": stamp,
        "split": split,
        "notes": notes,
        "config": config,
        "summary": summary,
        "by_type": by_type,
        "rows": rows,
    }
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def append_experiment(
    csv_path: Path, stamp: str, name: str, split: str, notes: str, summary: dict, config: dict
) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not csv_path.exists()
    row = {
        "timestamp": stamp,
        "run": name,
        "split": split,
        "notes": notes,
        **{key: _cell(value) for key, value in summary.items()},
        "config": json.dumps(config, sort_keys=True),
    }
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def _cell(value) -> str | int | float:
    if value is None:
        return ""
    return round(value, 4) if isinstance(value, float) else value


def _row_status(row: dict) -> str:
    if row["error"]:
        return "ERROR"
    if row["type"] == "unanswerable":
        return "refused" if row["refused"] else "ANSWERED (should refuse)"
    rank = row["first_relevant_rank"]
    return f"evidence at rank {rank}" if rank else "evidence MISSING"


def _print_summary(summary: dict, by_type: dict, run_path: Path) -> None:
    def pct(value):
        return "-" if value is None else f"{value:.0%}"

    print()
    print(f"Hit@k {pct(summary['hit_at_k'])} | evidence recall {pct(summary['evidence_recall'])}"
          f" | accuracy {pct(summary['answer_accuracy'])} ({summary['graded']} graded)"
          f" | correct refusals {pct(summary['correct_refusal_rate'])}"
          f" | false refusals {pct(summary['false_refusal_rate'])}"
          f" | errors {summary['errors']}")  # fmt: skip
    for qtype, s in by_type.items():
        print(f"  {qtype:<13} n={s['n']:<3} hit@k {pct(s['hit_at_k'])}"
              f"  evidence recall {pct(s['evidence_recall'])}")  # fmt: skip
    print(f"Run saved to {run_path}")
