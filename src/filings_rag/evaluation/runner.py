"""Run the eval set through the pipeline and record the results."""

from __future__ import annotations

import csv
import json
import re
from datetime import datetime
from pathlib import Path

from filings_rag.config import Settings
from filings_rag.evaluation.dataset import load_questions, select_split
from filings_rag.evaluation.judge import Judge, load_labels
from filings_rag.evaluation.metrics import (
    evidence_recall,
    first_relevant_rank,
    hit_rate,
    mean,
    mrr,
    percentile,
)
from filings_rag.llm import LLMError
from filings_rag.schema import EvalQuestion

# Tag each wrong answer by hand in the run file. The counts tell you what to fix next.
FAILURE_TYPES = ("parsing", "retrieval_miss", "ranking", "generation", "bad_label")

CSV_FIELDS = [
    "timestamp", "run", "split", "notes", "n", "errors",
    "hit_at_k", "mrr", "evidence_recall", "answer_accuracy", "graded",
    "hand_accuracy", "hand_graded",
    "correct_refusal_rate", "false_refusal_rate",
    "p50_latency_ms", "p95_latency_ms", "avg_input_tokens", "avg_output_tokens",
    "config",
]  # fmt: skip


def run_eval(
    settings: Settings, name: str, notes: str = "", split: str = "dev", limit: int | None = None
) -> dict:
    from filings_rag.agent import load_answerer  # imported here so the metrics load without it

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

    pipeline = load_answerer(settings)
    rows = []
    for i, question in enumerate(questions, start=1):
        row = evaluate_one(pipeline, question)
        rows.append(row)
        print(f"[{i}/{len(questions)}] {_row_status(row)}  {question.id}")
    # Grade once everything is answered: on a small GPU, alternating between the answer model
    # and a different judge model would reload one of them for every question.
    judge = Judge(settings)
    print(f"Grading the answers with {judge.model}...")
    grade_rows(judge, rows)
    attach_hand_grades(rows, _hand_labels(settings))
    _print_disagreements(rows)

    summary = summarize(rows, settings.top_k)
    by_type = summarize_by_type(rows, settings.top_k)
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
    """Run one question through the pipeline and score retrieval. grade_rows() grades it."""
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
    route = getattr(result, "route", "rag")
    if question.answerable and route != "financial_data":
        rank = first_relevant_rank(chunks, question.evidence)
        recall = evidence_recall(chunks, question.evidence)
    else:  # unanswerable, or answered from the XBRL facts with no excerpts to score
        rank = recall = None
    # For unanswerable questions, refusing is the right answer. grade_rows() grades the rest.
    correct = None if question.answerable else answer.refused
    return {
        **row,
        "error": None,
        "route": route,
        "answer": answer.text,
        "refused": answer.refused,
        "correct": correct,
        "judge_reason": None,
        "first_relevant_rank": rank,
        "evidence_recall": recall,
        "retrieved": [chunk.id for chunk in chunks],
        "cited": answer.cited_chunk_ids,
        "dropped_citations": answer.dropped_citations,  # excerpt numbers the model invented
        "latency_ms": round(result.total_ms),
        "retrieval_ms": round(result.retrieval_ms, 1),  # search alone, without the model call
        "input_tokens": answer.input_tokens,
        "output_tokens": answer.output_tokens,
        "unchecked_figures": answer.unchecked_figures,
        "steps": getattr(result, "steps", []),  # the agent's tool calls, with their results
        "failure_type": None,  # fill in by hand for wrong answers: one of FAILURE_TYPES
    }


def grade_rows(judge: Judge, rows: list[dict]) -> None:
    """Set `correct` and `judge_reason` on every answerable row, in place."""
    for row in rows:
        if row.get("error") or row["type"] == "unanswerable":
            continue
        try:
            verdict = judge.grade(
                row["question"], row["reference_answer"], row["answer"], row["refused"]
            )
        except LLMError as exc:  # a failed grade leaves the answer ungraded, not the run lost
            row["correct"], row["judge_reason"] = None, f"judge failed: {exc}"
        else:
            row["correct"], row["judge_reason"] = verdict.correct, verdict.reason


def attach_hand_grades(rows: list[dict], labels: list[dict]) -> None:
    """Set `hand_correct` on every answerable row, in place, from the hand labels: a refusal is
    wrong, an answer someone labelled gets that grade, any other answer None. The judge never
    sees these; they sit beside its verdict so a run shows where the two differ."""
    grades = {(label["id"], label["answer"]): label["correct"] for label in labels}
    for row in rows:
        if row.get("error") or row["type"] == "unanswerable":
            continue
        row["hand_correct"] = False if row["refused"] else grades.get((row["id"], row["answer"]))


def grade_run(settings: Settings, run_path: Path) -> dict:
    """Grade an earlier run's answers with the current judge, without rerunning the pipeline.

    Rewrites the run file's verdicts, hand grades and summaries, and the run's row in
    experiments.csv.
    """
    record = json.loads(run_path.read_text(encoding="utf-8"))
    judge = Judge(settings)
    print(f"Grading {record['run']} ({run_path.name}) with {judge.model}...")
    grade_rows(judge, record["rows"])
    attach_hand_grades(record["rows"], _hand_labels(settings))
    _print_disagreements(record["rows"])
    k = record["config"]["top_k"]
    record["summary"] = summarize(record["rows"], k)
    record["by_type"] = summarize_by_type(record["rows"], k)
    record["graded_by"] = judge.model
    run_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    update_experiment(settings.results_dir / "experiments.csv", record)
    _print_summary(record["summary"], record["by_type"], run_path)
    return record["summary"]


def rerun_errors(settings: Settings, run_path: Path) -> dict:
    """Run an earlier run's failed questions again (after a rate limit, say), then regrade.

    Only rows with an error run again, so a free plan's daily limit can spread one run over
    two days. The settings must match the run's, or its rows wouldn't be comparable.
    """
    from filings_rag.agent import load_answerer

    record = json.loads(run_path.read_text(encoding="utf-8"))
    # Through JSON, as the run file stored it (tuples come back as lists).
    if record["config"] != json.loads(json.dumps(settings.snapshot())):
        raise SystemExit(
            "These settings differ from the run's. Use the same ones (and --agent if it had it)."
        )
    failed = [i for i, row in enumerate(record["rows"]) if row.get("error")]
    if not failed:
        print("No failed questions in this run.")
        return record["summary"]
    questions = {q.id: q for q in load_questions(settings.eval_path)}
    pipeline = load_answerer(settings)
    for n, i in enumerate(failed, start=1):
        row = evaluate_one(pipeline, questions[record["rows"][i]["id"]])
        record["rows"][i] = row
        print(f"[{n}/{len(failed)}] {_row_status(row)}  {row['id']}")
    # Saved before grading, so a judge failure doesn't lose the new answers.
    run_path.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return grade_run(settings, run_path)


def summarize_by_type(rows: list[dict], k: int) -> dict:
    return {t: summarize([r for r in rows if r["type"] == t], k)
            for t in sorted({r["type"] for r in rows})}  # fmt: skip


def summarize(rows: list[dict], k: int) -> dict:
    done = [r for r in rows if r.get("error") is None]
    answerable = [r for r in done if r["type"] != "unanswerable"]
    unanswerable = [r for r in done if r["type"] == "unanswerable"]
    # Retrieval is scored on the questions retrieval answered, not those answered from facts.
    searched = [r for r in answerable if r.get("route") != "financial_data"]
    ranks = [r["first_relevant_rank"] for r in searched]
    graded = [r["correct"] for r in answerable if r["correct"] is not None]
    hand = [r["hand_correct"] for r in answerable if r.get("hand_correct") is not None]
    latencies = [r["latency_ms"] for r in done]
    return {
        "n": len(rows),
        "errors": len(rows) - len(done),
        "hit_at_k": hit_rate(ranks, k),
        "mrr": mrr(ranks),
        "evidence_recall": mean([r["evidence_recall"] for r in searched]),
        "answer_accuracy": mean(graded),
        "graded": len(graded),
        "hand_accuracy": mean(hand),
        "hand_graded": len(hand),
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


def update_experiment(csv_path: Path, record: dict) -> None:
    """Replace a run's summary columns in experiments.csv after regrading or rerunning it."""
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    run = (record["timestamp"], record["run"])
    matches = [r for r in rows if (r["timestamp"], r["run"]) == run]
    if len(matches) != 1:
        raise SystemExit(f"Expected 1 row for {record['run']} in {csv_path}, found {len(matches)}.")
    for column in CSV_FIELDS:
        if column in record["summary"]:
            matches[0][column] = _cell(record["summary"][column])
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def _hand_labels(settings: Settings) -> list[dict]:
    path = settings.judge_labels_path
    return load_labels(path) if path.exists() else []


def _print_disagreements(rows: list[dict]) -> None:
    for row in rows:
        judge, hand = row.get("correct"), row.get("hand_correct")
        if judge is not None and hand is not None and judge != hand:
            print(
                f"  judge says {'correct' if judge else 'wrong'}, hand grade says"
                f" {'correct' if hand else 'wrong'}: {row['id']}. {row['judge_reason']}"
            )


def _cell(value) -> str | int | float:
    if value is None:
        return ""
    return round(value, 4) if isinstance(value, float) else value


def _row_status(row: dict) -> str:
    if row["error"]:
        return f"ERROR {row['error'][:80]}"
    route = "" if row.get("route", "rag") == "rag" else f"[{row['route']}] "
    if row["type"] == "unanswerable":
        return route + ("refused" if row["refused"] else "ANSWERED (should refuse)")
    if row.get("route") == "financial_data":
        return route + ("refused" if row["refused"] else "answered")
    rank = row["first_relevant_rank"]
    status = f"evidence at rank {rank}" if rank else "evidence MISSING"
    return route + (f"{status}, refused" if row["refused"] else f"{status}, answered")


def _print_summary(summary: dict, by_type: dict, run_path: Path) -> None:
    def pct(value):
        return "-" if value is None else f"{value:.0%}"

    accuracy = f"accuracy {pct(summary['answer_accuracy'])} ({summary['graded']} graded)"
    if summary.get("hand_graded"):
        accuracy += f", by hand {pct(summary['hand_accuracy'])} ({summary['hand_graded']})"
    print()
    print(f"Hit@k {pct(summary['hit_at_k'])} | evidence recall {pct(summary['evidence_recall'])}"
          f" | {accuracy}"
          f" | correct refusals {pct(summary['correct_refusal_rate'])}"
          f" | false refusals {pct(summary['false_refusal_rate'])}"
          f" | errors {summary['errors']}")  # fmt: skip
    for qtype, s in by_type.items():
        print(f"  {qtype:<13} n={s['n']:<3} hit@k {pct(s['hit_at_k'])}"
              f"  evidence recall {pct(s['evidence_recall'])}"
              f"  accuracy {pct(s['answer_accuracy'])}")  # fmt: skip
    print(f"Run saved to {run_path}")
