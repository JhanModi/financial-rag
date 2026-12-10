import pytest

from filings_rag.generation import SYSTEM_PROMPT, AnswerSchema, Generator, build_prompt
from filings_rag.llm import Usage
from filings_rag.schema import Chunk, RetrievedChunk

CHUNKS = [
    RetrievedChunk(Chunk("AAPL_2024_00105", "AAPL", 2024, "R&D | 2024: $31,370", "Item 7"), 0.8),
    RetrievedChunk(Chunk("AAPL_2024_00007", "AAPL", 2024, "Apple designs iPhone.", None), 0.7),
    RetrievedChunk(Chunk("NVDA_2025_00198", "NVDA", 2025, "R&D | 2025: 9.9", "Item 7"), 0.6),
]


class FakeLLM:
    """Returns a fixed reply and records what it was asked, so no test calls the API."""

    def __init__(self, reply: AnswerSchema):
        self.reply = reply
        self.calls = []

    def structured(self, system, user, schema):
        self.calls.append((system, user, schema))
        return self.reply, Usage(input_tokens=1200, output_tokens=80, latency_ms=900, model="m")


def answer_with(reply: AnswerSchema, chunks=CHUNKS):
    llm = FakeLLM(reply)
    return Generator(settings=None, llm=llm).answer("How much did Apple spend on R&D?", chunks), llm


def test_the_prompt_numbers_and_labels_every_excerpt():
    prompt = build_prompt("  How much did Apple spend on R&D?  ", CHUNKS)
    assert '<excerpt number="1" source="Apple (AAPL) 10-K, fiscal year 2024, Item 7">' in prompt
    assert '<excerpt number="2" source="Apple (AAPL) 10-K, fiscal year 2024">' in prompt
    assert '<excerpt number="3" source="NVIDIA (NVDA) 10-K, fiscal year 2025, Item 7">' in prompt
    assert "R&D | 2024: $31,370" in prompt
    assert prompt.endswith("\n\nQuestion: How much did Apple spend on R&D?")


def test_citations_become_chunk_ids():
    reply = AnswerSchema(
        answer="Apple spent $31,370 million [1].", cited_sources=[1], refused=False
    )
    answer, llm = answer_with(reply)
    assert answer.text == "Apple spent $31,370 million [1]."
    assert answer.cited_chunk_ids == ["AAPL_2024_00105"]
    assert not answer.refused
    assert (answer.input_tokens, answer.output_tokens) == (1200, 80)
    [(system, user, schema)] = llm.calls
    assert system == SYSTEM_PROMPT and schema is AnswerSchema
    assert user == build_prompt("How much did Apple spend on R&D?", CHUNKS)


def test_markers_in_the_text_count_as_citations():
    reply = AnswerSchema(
        answer="It was $31,370 million [1, 3], see also [2].", cited_sources=[1], refused=False
    )
    answer, _ = answer_with(reply)
    assert answer.cited_chunk_ids == ["AAPL_2024_00105", "AAPL_2024_00007", "NVDA_2025_00198"]


def test_invented_excerpt_numbers_are_dropped_and_recorded():
    reply = AnswerSchema(
        answer="It was $31,370 million [1][9].", cited_sources=[1, 7], refused=False
    )
    answer, _ = answer_with(reply)
    assert answer.cited_chunk_ids == ["AAPL_2024_00105"]
    assert answer.dropped_citations == [7, 9]


def test_a_refusal_stays_a_refusal_and_cites_nothing():
    reply = AnswerSchema(
        answer="The excerpts don't give Apple's R&D.", cited_sources=[1, 2, 3], refused=True
    )
    answer, _ = answer_with(reply)
    assert answer.refused
    assert answer.cited_chunk_ids == []


def test_no_chunks_refuses_without_calling_the_model():
    reply = AnswerSchema(answer="unused", cited_sources=[], refused=False)
    answer, llm = answer_with(reply, chunks=[])
    assert answer.refused
    assert llm.calls == []


@pytest.mark.parametrize("rule", ["square brackets", "refused to true", "instruction"])
def test_the_system_prompt_covers_citations_refusals_and_injected_text(rule):
    assert rule in SYSTEM_PROMPT
