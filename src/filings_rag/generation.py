"""Turn retrieved chunks into a cited answer, or an honest refusal."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from filings_rag.config import Settings
from filings_rag.llm import LLMClient
from filings_rag.schema import Answer, RetrievedChunk


class AnswerSchema(BaseModel):
    """The JSON the model must return. Change it as your prompt evolves."""

    model_config = ConfigDict(extra="forbid")  # structured outputs need additionalProperties: false

    answer: str
    cited_sources: list[int]  # the [n] numbers of the excerpts the answer relies on
    refused: bool  # true when the excerpts don't contain the answer


class Generator:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.llm = LLMClient(settings)

    def answer(self, question: str, chunks: list[RetrievedChunk]) -> Answer:
        """TODO (Week 1): build the prompt, call the model, and map its reply to an Answer.

        1. Number the excerpts [1]..[k] and label each with its source (ticker, fiscal year,
           section if known).
        2. System prompt: answer only from the excerpts, cite [n] for every claim, and set
           refused=true instead of guessing when the excerpts don't contain the answer.
        3. reply, usage = self.llm.structured(system, user, AnswerSchema)
        4. Map cited_sources back to chunk ids. Drop numbers outside 1..k: models sometimes
           invent them, and how often that happens is worth tracking.
        5. Return Answer(text=..., cited_chunk_ids=..., refused=..., input_tokens=...,
           output_tokens=...).
        """
        raise NotImplementedError("Generator.answer in src/filings_rag/generation.py")
