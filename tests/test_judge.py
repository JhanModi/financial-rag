import json
from dataclasses import replace

import pytest

from filings_rag.config import PROJECT_ROOT
from filings_rag.evaluation.judge import (
    JUDGE_PROMPT,
    Judge,
    VerdictSchema,
    agreement,
    build_judge_prompt,
    load_labels,
)
from filings_rag.llm import Usage


class FakeLLM:
    """Says "correct" when the answer contains the reference's first word, that it doesn't
    answer when it says "don't contain", and that a figure is off when it says "off". Records
    calls. `honest_non_answers` makes it also tick `correct` for a non-answer, and
    `right_winner_passes` for a wrong figure: the mistakes small judges made."""

    def __init__(self, honest_non_answers=False, right_winner_passes=False):
        self.calls = []
        self.honest_non_answers = honest_non_answers
        self.right_winner_passes = right_winner_passes

    def structured(self, system, user, schema):
        self.calls.append((system, user, schema))
        reference = user.split("<reference_answer>")[1].split("</reference_answer>")[0]
        answer = user.split("<candidate_answer>")[1].split("</candidate_answer>")[0]
        figure = reference.split()[0]
        answers = "don't contain" not in answer
        figures = "off" not in answer
        correct = (
            figure in answer
            or (not answers and self.honest_non_answers)
            or (not figures and self.right_winner_passes)
        )
        reply = schema(
            reason=f"looked for {figure}",
            answers_question=answers,
            figures_match=figures,
            correct=correct,
        )
        return reply, Usage(10, 5, 1, "x")


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def judge(settings, llm):
    return Judge(settings, llm=llm)


def test_the_judge_sends_question_reference_and_answer(judge, llm):
    args = ("R&D in 2024?", "$31,370 million", "It was $31,370 million [1].")
    verdict = judge.grade(*args)
    assert verdict.correct is True
    assert verdict.reason == "looked for $31,370"
    [(system, user, schema)] = llm.calls
    assert (system, schema) == (JUDGE_PROMPT, VerdictSchema)
    assert user == build_judge_prompt(*args)
    assert "<question>R&D in 2024?</question>" in user


def test_a_wrong_figure_is_wrong(judge):
    verdict = judge.grade("R&D in 2024?", "$31,370 million", "It was $29,915 million.")
    assert verdict.correct is False


def test_a_refusal_is_wrong_without_a_model_call(judge, llm):
    verdict = judge.grade("R&D in 2024?", "$31,370 million", "Not in the excerpts.", refused=True)
    assert verdict.correct is False
    assert llm.calls == []


@pytest.mark.parametrize(
    "answer",
    [
        "The provided excerpts do not contain the 2025 figure.",
        "The excerpts don\u2019t state how many people work at Amazon; 2024 was 1,556,000.",
        "NVIDIA's workforce size is not explicitly stated in the provided excerpts.",
        "The filings do not disclose that amount.",
    ],
)
def test_saying_the_excerpts_lack_it_is_wrong_without_a_model_call(judge, llm, answer):
    verdict = judge.grade("How many employees?", "1,576,000", answer)
    assert verdict.correct is False
    assert llm.calls == []


@pytest.mark.parametrize(
    "answer",
    [
        "Apple had about 164,000 employees [1].",
        "Revenue rose; the text shows growth in every segment.",
        "The 10-K states R&D of $31,370 million.",
    ],
)
def test_ordinary_answers_go_to_the_model(judge, llm, answer):
    judge.grade("Q?", "164,000", answer)
    assert len(llm.calls) == 1


def test_an_answer_saying_the_excerpts_lack_it_is_wrong_even_if_marked_correct(settings):
    # refused=False: the answerer didn't flag it, but the text is still a non-answer.
    judge = Judge(settings, llm=FakeLLM(honest_non_answers=True))
    answer = "The excerpts don't contain the 2024 figure; 2023 was $31,370 million."
    verdict = judge.grade("R&D in 2024?", "$31,370 million", answer, refused=False)
    assert verdict.correct is False


def test_a_wrong_figure_is_wrong_even_with_the_right_winner(settings):
    judge = Judge(settings, llm=FakeLLM(right_winner_passes=True))
    answer = "Microsoft spent more: $32,488 million against NVIDIA's off-figure $13,697 million."
    verdict = judge.grade("Who spent more on R&D?", "Microsoft: $32,488 million", answer)
    assert verdict.correct is False


def test_the_prompt_checks_both_sides_of_a_comparison():
    assert "figures_match" in JUDGE_PROMPT
    assert "check both sides" in JUDGE_PROMPT


def test_the_prompt_says_a_missing_answer_is_never_correct():
    assert "answers_question" in JUDGE_PROMPT
    assert "don't contain" in JUDGE_PROMPT


def test_the_judge_runs_on_judge_model(settings, monkeypatch):
    models = []
    monkeypatch.setattr(
        "filings_rag.evaluation.judge.load_llm",
        lambda s: models.append((s.llm_provider, s.llm_model)),
    )
    hosted = replace(settings, llm_provider="openai", llm_model="answerer", judge_model="grader")
    Judge(hosted)
    assert models == [("ollama", "grader")]  # a hosted answer model is still graded locally


def test_the_verdict_gives_its_reason_before_deciding():
    properties = list(VerdictSchema.model_json_schema()["properties"])
    assert properties == ["reason", "answers_question", "figures_match", "correct"]


# --- agreement with hand labels ----------------------------------------------------------------


def test_agreement_counts_both_kinds_of_disagreement():
    stats = agreement([True, True, False, False], [True, False, True, False])
    assert (stats["n"], stats["agreement"]) == (4, 0.5)
    assert (stats["passed_wrong"], stats["failed_correct"]) == (1, 1)
    assert stats["kappa"] == pytest.approx(0.0)


def test_kappa_is_zero_for_a_judge_that_always_says_correct():
    stats = agreement([True, True, True, False], [True, True, True, True])
    assert stats["agreement"] == 0.75
    assert stats["kappa"] == pytest.approx(0.0)


def test_kappa_is_one_for_perfect_agreement():
    assert agreement([True, False, True], [True, False, True])["kappa"] == 1.0


def test_agreement_needs_one_verdict_per_label():
    with pytest.raises(ValueError):
        agreement([True], [True, False])


def test_load_labels_skips_blank_lines(tmp_path):
    path = tmp_path / "labels.jsonl"
    label = {"id": "q1", "question": "Q?", "reference": "1", "answer": "1", "correct": True}
    path.write_text(json.dumps(label) + "\n\n", encoding="utf-8")
    assert load_labels(path) == [label]


def test_the_hand_labels_are_well_formed():
    labels = load_labels(PROJECT_ROOT / "data" / "eval" / "judge_labels.jsonl")
    assert len(labels) >= 20
    for label in labels:
        assert {"id", "question", "reference", "answer", "correct"} <= label.keys()
        assert isinstance(label["correct"], bool)
    assert len({(label["id"], label["answer"]) for label in labels}) == len(labels)
