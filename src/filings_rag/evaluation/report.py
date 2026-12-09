"""Render results/experiments.csv as a markdown table for the README."""

from __future__ import annotations

import csv
import json
from pathlib import Path

COLUMNS = [
    ("run", "Run"),
    ("split", "Split"),
    ("n", "N"),
    ("k", "k"),
    ("hit_at_k", "Hit@k"),
    ("mrr", "MRR"),
    ("evidence_recall", "Evidence recall"),
    ("answer_accuracy", "Accuracy"),
    ("correct_refusal_rate", "Correct refusals"),
    ("false_refusal_rate", "False refusals"),
    ("p50_latency_ms", "p50 latency (ms)"),
    ("notes", "Notes"),
]
PERCENT = {
    "hit_at_k", "evidence_recall", "answer_accuracy", "correct_refusal_rate", "false_refusal_rate"
}  # fmt: skip


def markdown_table(csv_path: Path) -> str:
    if not csv_path.exists():
        return "No experiments yet. Run `filings-rag eval --name baseline` first."
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    header = "| " + " | ".join(label for _, label in COLUMNS) + " |"
    divider = "|" + "|".join("---" for _ in COLUMNS) + "|"
    body = ["| " + " | ".join(_format(key, row) for key, _ in COLUMNS) + " |" for row in rows]
    return "\n".join([header, divider, *body])


def _format(key: str, row: dict) -> str:
    if key == "k":
        return str(json.loads(row.get("config") or "{}").get("top_k", "-"))
    raw = row.get(key, "")
    if raw == "":
        return "-"
    if key in PERCENT:
        return f"{float(raw):.0%}"
    if key == "mrr":
        return f"{float(raw):.2f}"
    if key == "p50_latency_ms":
        return f"{float(raw):,.0f}"
    return raw.replace("|", "\\|")
