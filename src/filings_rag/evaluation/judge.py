"""Grade whether an answer is correct."""

from __future__ import annotations

from filings_rag.schema import Answer, EvalQuestion


def judge_answer(question: EvalQuestion, answer: Answer) -> bool | None:
    """TODO (Week 2): decide whether `answer` is correct, given question.answer as the reference.

    Returning None means "not graded": the eval still runs and the accuracy column stays empty.

    Options:
      - Rules for numbers: normalize "$1.2 billion" and "1,200 million" to the same value first.
      - An LLM judge: LLMClient.structured() with a schema like {"correct": bool, "reason": str}.
        Before you trust it, grade about 20 answers by hand and check how often it agrees.
    """
    return None
