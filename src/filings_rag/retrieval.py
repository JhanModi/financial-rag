"""Find the chunks most relevant to a question.

Three modes, chosen by `retrieval` in config.py:
  - dense: embed the question with the same model that embedded the chunks, then ask Qdrant
    for the closest vectors by cosine similarity. Meaning matches, not word matches, which is
    also its weak spot: exact numbers, names and table row labels don't embed well.
  - bm25: keyword search (bm25.py) over every chunk in the index.
  - hybrid: both, merged by reciprocal rank fusion. Each mode returns its top
    `hybrid_candidates`, and a chunk scores 1 / (rrf_k + rank) in each list it appears in. Ranks
    are comparable where cosine and BM25 scores aren't, and a chunk both modes like wins.

Any mode can be followed by reranking (`reranker` in config.py): take the mode's top
`rerank_candidates`, score each against the question with a cross-encoder, keep the best k.
An embedding model encodes question and chunk separately and compares two vectors; a
cross-encoder reads them together, so it can check that the chunk is about the company, year
and line item asked. Too slow to run over every chunk, so it only reorders the candidates.

A question that names two or more companies ("Did Apple or Microsoft spend more on R&D?") is
split by company (`split_by_company`): one search per company, restricted to its filings, each
with its own share of 2k slots (k each for two companies), taking turns. Otherwise the company
that matches best fills all k, and the answer model sees one side of the comparison. Sharing
just k slots between them was worse: a company's evidence is often 3rd or 4th in its own list.

Abbreviations (`spell_out_abbreviations`): "R&D" becomes "research and development" before
any search, since the filings mostly spell it out and BM25's tokenizer drops single letters.
The answer model still sees the question as asked.

Week 2 idea still open, one change per eval run:
  - Year filters: the year in the question narrows the filings too. Riskier: each 10-K also
    reports the prior year, so the answer may sit in the next year's filing.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from typing import Any, Protocol

from qdrant_client import models

from filings_rag.bm25 import BM25Index
from filings_rag.config import Settings
from filings_rag.generation import source_label
from filings_rag.indexing import BUILD_SETTINGS, Embedder, build_info, load_embedder, open_index
from filings_rag.schema import Chunk, RetrievedChunk

RETRIEVAL_MODES = ("dense", "bm25", "hybrid")

# The names a question may use for each company, matched as whole words, case ignored.
COMPANY_NAMES = {
    "AAPL": ("apple", "aapl"),
    "MSFT": ("microsoft", "msft"),
    "NVDA": ("nvidia", "nvda"),
    "AMZN": ("amazon", "amzn", "aws"),
    "GOOGL": ("alphabet", "google", "googl"),
}
_COMPANY_PATTERNS = {
    ticker: re.compile(r"\b(?:" + "|".join(names) + r")\b", re.IGNORECASE)
    for ticker, names in COMPANY_NAMES.items()
}


# Abbreviations questions use where the filings mostly spell the words out.
ABBREVIATIONS = {
    "R&D": "research and development",
    "SG&A": "selling, general and administrative",
    "PP&E": "property and equipment",
}
_ABBREVIATION_PATTERNS = [
    (re.compile(rf"(?<![A-Za-z]){re.escape(short)}(?![A-Za-z])", re.IGNORECASE), words)
    for short, words in ABBREVIATIONS.items()
]


def spell_out(query: str) -> str:
    """The query with ABBREVIATIONS written out. "IPR&D" is left alone."""
    for pattern, words in _ABBREVIATION_PATTERNS:
        query = pattern.sub(words, query)
    return query


def companies_in(question: str) -> list[str]:
    """The tickers of the companies a question names, in the order it first names them."""
    found = []
    for ticker, pattern in _COMPANY_PATTERNS.items():
        match = pattern.search(question)
        if match:
            found.append((match.start(), ticker))
    return [ticker for _, ticker in sorted(found)]


class Reranker(Protocol):
    """What reranking needs from a cross-encoder. fastembed's TextCrossEncoder fits."""

    def rerank(self, query: str, documents: Iterable[str], **kwargs: Any) -> Iterable[float]: ...


def load_reranker(settings: Settings) -> Reranker:
    from fastembed.rerank.cross_encoder import TextCrossEncoder  # slow import, as for embeddings

    # The first call downloads the model into data/models/. It runs on the CPU.
    return TextCrossEncoder(settings.reranker, cache_dir=str(settings.models_dir))


class Retriever:
    """Loads the embedding model and opens the index once, then serves many searches.

    Qdrant's local mode locks data/index/ while a client has it open, so close the retriever
    (or use it in a `with` block) before rebuilding the index from the same program.
    """

    def __init__(
        self,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
    ):
        if settings.retrieval not in RETRIEVAL_MODES:
            raise ValueError(
                f"retrieval must be one of {', '.join(RETRIEVAL_MODES)}, got {settings.retrieval!r}"
            )
        self.settings = settings
        check_index(settings)  # before the model load, so a bad index fails fast
        self.embedder = embedder or load_embedder(settings)
        self.client = open_index(settings)
        self.chunks: list[Chunk] = []
        self.keywords: BM25Index | None = None
        if settings.retrieval != "dense":
            # Read from the index itself, so keyword and dense search see the same chunks.
            self.chunks = self._all_chunks()
            self.keywords = BM25Index([keyword_text(chunk) for chunk in self.chunks])
        self.reranker: Reranker | None = None
        if settings.reranker:
            self.reranker = reranker or load_reranker(settings)

    def search(self, query: str, k: int, ticker: str | None = None) -> list[RetrievedChunk]:
        """The k most relevant chunks for `query`, best first; only `ticker`'s, if given.

        A query naming several companies gets up to 2k, split between them (_by_company).
        """
        if not query.strip():
            raise ValueError("The query is empty.")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}.")
        if self.settings.spell_out_abbreviations:
            query = spell_out(query)
        if ticker is None and self.settings.split_by_company:
            tickers = companies_in(query)
            if len(tickers) > 1:
                return self._by_company(query, k, tickers)
        if self.reranker is None:
            return self._first_stage(query, k, ticker)
        candidates = self._first_stage(query, max(k, self.settings.rerank_candidates), ticker)
        return self._rerank(query, candidates, k)

    def _by_company(self, query: str, k: int, tickers: list[str]) -> list[RetrievedChunk]:
        """One search per company, the same question each time, each returning its share of
        2k: k for two companies, 4 each of 10 for three. The companies take turns, in the order
        the question names them: 1st of A, 1st of B, 2nd of A, and so on."""
        share = -(-2 * k // len(tickers))  # 2k / companies, rounded up
        results = [self.search(query, share, ticker) for ticker in tickers]
        merged: list[RetrievedChunk] = []
        for rank in range(share):
            merged.extend(found[rank] for found in results if rank < len(found))
        return merged[: 2 * k]

    def _first_stage(self, query: str, k: int, ticker: str | None = None) -> list[RetrievedChunk]:
        """The k best chunks by the retrieval mode alone."""
        if self.settings.retrieval == "dense":
            return self._dense(query, k, ticker)
        if self.settings.retrieval == "bm25":
            return self._bm25(query, k, ticker)
        n = max(k, self.settings.hybrid_candidates)
        dense, keyword = self._dense(query, n, ticker), self._bm25(query, n, ticker)
        fused = reciprocal_rank_fusion(
            [[r.chunk.id for r in dense], [r.chunk.id for r in keyword]], self.settings.rrf_k
        )
        chunks = {r.chunk.id: r.chunk for r in dense + keyword}
        return [RetrievedChunk(chunk=chunks[cid], score=score) for cid, score in fused[:k]]

    def _rerank(self, query: str, candidates: list[RetrievedChunk], k: int) -> list[RetrievedChunk]:
        """Rescore the candidates with the cross-encoder, which reads the same source label and
        text as BM25, and keep the k best. Ties keep the first stage's order."""
        assert self.reranker is not None
        texts = [keyword_text(candidate.chunk) for candidate in candidates]
        scores = [float(score) for score in self.reranker.rerank(query, texts)]
        order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        return [RetrievedChunk(chunk=candidates[i].chunk, score=scores[i]) for i in order[:k]]

    def _dense(self, query: str, k: int, ticker: str | None = None) -> list[RetrievedChunk]:
        [vector] = self.embedder.query_embed(query)
        only = None
        if ticker is not None:
            match = models.MatchValue(value=ticker)
            only = models.Filter(must=[models.FieldCondition(key="ticker", match=match)])
        hits = self.client.query_points(
            self.settings.collection_name,
            query=[float(x) for x in vector],
            query_filter=only,
            limit=k,
        ).points
        return [RetrievedChunk(chunk=Chunk.from_dict(hit.payload), score=hit.score) for hit in hits]

    def _bm25(self, query: str, k: int, ticker: str | None = None) -> list[RetrievedChunk]:
        assert self.keywords is not None
        # For one company, rank every matching chunk and keep that company's: a few ms.
        hits = self.keywords.search(query, k if ticker is None else len(self.chunks))
        found = [
            RetrievedChunk(chunk=self.chunks[doc], score=score)
            for doc, score in hits
            if ticker is None or self.chunks[doc].ticker == ticker
        ]
        return found[:k]

    def _all_chunks(self) -> list[Chunk]:
        chunks, offset = [], None
        while True:
            points, offset = self.client.scroll(
                self.settings.collection_name, limit=1000, offset=offset, with_payload=True
            )
            chunks.extend(Chunk.from_dict(point.payload) for point in points)
            if offset is None:
                return sorted(chunks, key=lambda chunk: chunk.id)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Retriever:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def keyword_text(chunk: Chunk) -> str:
    """What BM25 indexes and the reranker reads: the chunk's source label, then its text.

    A filing calls itself "the Company" or "we", so most chunks never name their company or
    fiscal year. Without the label, "Apple's R&D in fiscal 2024" would match every company's
    R&D row equally. The label is the one the answer model sees for each excerpt.
    """
    return f"{source_label(chunk)}\n{chunk.text}"


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge rankings of ids: each id scores the sum of 1 / (k + rank) over the lists it's in.

    k = 60 is the value from the original paper (Cormack et al., 2009): large enough that a
    single first place doesn't outweigh appearing in both lists. Ties keep the order in which
    ids first appear, so the first ranking (dense) wins them.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1 / (k + rank)
    return sorted(scores.items(), key=lambda item: item[1], reverse=True)


def check_index(settings: Settings) -> dict:
    """Stop unless the index exists and was built with the settings in config.py.

    An index built with other settings would make eval logs credit results to a configuration
    that didn't produce them. A different embedding model is worse: its vectors live in another
    space, so every score would be meaningless.
    """
    info = build_info(settings)
    if info is None:  # build.json is written last, so a crashed build counts as no index
        raise SystemExit(f"No index in {settings.index_dir}. Run `filings-rag build-index` first.")
    changed = [
        f"{key}: index {info.get(key)!r}, config.py {getattr(settings, key)!r}"
        for key in BUILD_SETTINGS
        if info.get(key) != getattr(settings, key)
    ]
    if changed:
        raise SystemExit(
            "The index was built with different settings than config.py:\n  "
            + "\n  ".join(changed)
            + "\nRun `filings-rag build-index` to rebuild it, or change config.py back."
        )
    return info
