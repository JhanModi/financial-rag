"""Retrieve, then generate. The one entry point the CLI, the eval and a future UI all share."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from filings_rag.config import Settings, get_settings
from filings_rag.generation import Generator
from filings_rag.retrieval import Retriever
from filings_rag.schema import Answer, RetrievedChunk


@dataclass
class PipelineResult:
    question: str
    retrieved: list[RetrievedChunk]
    answer: Answer
    retrieval_ms: float
    generation_ms: float
    # Which source answered (agent.py): "rag" when there's no router, else "financial_data",
    # "filing_text", or "fallback" (financial_data found nothing, so RAG answered).
    route: str = "rag"
    steps: list[dict] = field(default_factory=list)  # the agent's tool calls and results

    @property
    def total_ms(self) -> float:
        return self.retrieval_ms + self.generation_ms


class RagPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or get_settings()
        self.retriever = Retriever(self.settings)
        self.generator = Generator(self.settings)

    def run(self, question: str) -> PipelineResult:
        start = time.perf_counter()
        retrieved = self.retriever.search(question, k=self.settings.top_k)
        retrieved_at = time.perf_counter()
        answer = self.generator.answer(question, retrieved)
        done = time.perf_counter()
        return PipelineResult(
            question=question,
            retrieved=retrieved,
            answer=answer,
            retrieval_ms=(retrieved_at - start) * 1000,
            generation_ms=(done - retrieved_at) * 1000,
        )
