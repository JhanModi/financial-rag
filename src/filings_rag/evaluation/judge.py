"""Grade whether an answer is correct, against the eval set's reference answer.

An LLM judge, because answers state the same fact many ways ("$2.3 billion", "$2,315 million")
and explain in their own words, which rules can't follow. One rule needs no model: a refusal to
an answerable question is wrong.

The judge sees the question, the reference answer and the candidate answer, not the excerpts.
It grades correctness against the reference, not faithfulness to the sources (generation.py
checks citations). It runs on the local model by default (judge_model in config.py), so grading
is free.

A judge is a measurement, so measure it first: `filings-rag check-judge` grades the hand-labelled
answers in data/eval/judge_labels.jsonl and reports how often the judge agrees.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from filings_rag.config import Settings
from filings_rag.llm import LLM, load_llm

JUDGE_PROMPT = """\
You grade answers to questions about companies' annual reports (10-K filings). You get a \
question, a reference answer that is known to be correct, and a candidate answer. The question \
has an answer: the reference.

Decide two things, in order.

1. answers_question: does the candidate give an answer to the question asked? It does not if \
it says the excerpts, filings or sources don't contain, state, show or provide the information, \
even when it adds related figures (another year, another item) or explains what is missing. \
Saying the answer is missing is never correct here, because the reference shows it exists.

2. correct: if it answers, does it give the same key facts as the reference?
- The same figures, for the same company and period. Wording, length and citation markers \
like [2] don't matter.
- A figure may be written differently but must be the same value: "$2.3 billion" matches \
"$2,315 million" (rounded), and "approximately 1.2 million" matches "1,204,000". A figure from \
another year, another line item or another company is wrong, however close it is.
- Every figure the candidate states must agree with the reference. Extra correct detail is \
fine; an extra wrong figure makes the answer wrong.
- For a comparison, the candidate must get the outcome right (which is larger, or the size and \
direction of the change), and every figure it gives.

Give a one-sentence reason first, then answers_question, then correct."""


class VerdictSchema(BaseModel):
    """The judge's reply. The reason comes first so the model explains before it decides, and
    answers_question is asked on its own: folded into `correct`, small models graded "the
    excerpts don't contain it" as a correct, honest answer."""

    model_config = ConfigDict(extra="forbid")

    reason: str
    answers_question: bool
    correct: bool


@dataclass
class Verdict:
    correct: bool
    reason: str


class Judge:
    def __init__(self, settings: Settings, llm: LLM | None = None):
        self.model = settings.judge_model
        self.llm = llm or load_llm(replace(settings, llm_model=settings.judge_model))

    def grade(self, question: str, reference: str, answer: str, refused: bool = False) -> Verdict:
        if refused:
            return Verdict(False, "Refused a question the filings answer.")
        reply, _usage = self.llm.structured(
            JUDGE_PROMPT, build_judge_prompt(question, reference, answer), VerdictSchema
        )
        # A non-answer is wrong even if the model also ticked `correct` for being honest.
        return Verdict(reply.answers_question and reply.correct, reply.reason)


def build_judge_prompt(question: str, reference: str, answer: str) -> str:
    return (
        f"<question>{question}</question>\n"
        f"<reference_answer>{reference}</reference_answer>\n"
        f"<candidate_answer>{answer}</candidate_answer>"
    )


# --- checking the judge against hand labels --------------------------------------------------


def load_labels(path: Path) -> list[dict]:
    """Hand-graded answers: id, question, reference, answer, correct (bool), note, runs."""
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def agreement(human: list[bool], judge: list[bool]) -> dict:
    """How often the judge agrees with the hand labels, and how it disagrees.

    kappa (Cohen's) corrects agreement for chance: a judge that always says "correct" agrees as
    often as the labels say correct, yet scores kappa 0. Above 0.8 is strong agreement.
    """
    if len(human) != len(judge) or not human:
        raise ValueError("Need the same, non-zero number of labels and verdicts.")
    n = len(human)
    agreed = sum(h == j for h, j in zip(human, judge, strict=True)) / n
    human_yes, judge_yes = sum(human) / n, sum(judge) / n
    chance = human_yes * judge_yes + (1 - human_yes) * (1 - judge_yes)
    kappa = 1.0 if chance == 1 else (agreed - chance) / (1 - chance)
    return {
        "n": n,
        "agreement": agreed,
        "kappa": kappa,
        # Passing a wrong answer is the worse mistake: it makes a run look better than it is.
        "passed_wrong": sum(j and not h for h, j in zip(human, judge, strict=True)),
        "failed_correct": sum(h and not j for h, j in zip(human, judge, strict=True)),
    }


def run_check_judge(settings: Settings, path: Path | None = None) -> dict:
    path = path or settings.judge_labels_path
    labels = load_labels(path)
    if not labels:
        raise SystemExit(f"No labels in {path}.")
    judge = Judge(settings)
    print(f"Grading {len(labels)} hand-labelled answers with {judge.model}...")
    verdicts = []
    for label in labels:
        verdict = judge.grade(label["question"], label["reference"], label["answer"])
        verdicts.append(verdict)
        if verdict.correct != label["correct"]:
            print(
                f"\n  DISAGREE {label['id']}: hand {_word(label['correct'])},"
                f" judge {_word(verdict.correct)}\n"
                f"    reference: {label['reference']}\n"
                f"    answer:    {label['answer']}\n"
                f"    judge:     {verdict.reason}"
                + (f"\n    hand note: {label['note']}" if label.get("note") else "")
            )
    stats = agreement([label["correct"] for label in labels], [v.correct for v in verdicts])
    print(
        f"\nAgreement {stats['agreement']:.0%} ({stats['n']} answers), kappa {stats['kappa']:.2f}."
        f" Passed {stats['passed_wrong']} wrong answers, failed {stats['failed_correct']} correct"
        " ones."
    )
    return stats


def _word(correct: bool) -> str:
    return "correct" if correct else "wrong"
