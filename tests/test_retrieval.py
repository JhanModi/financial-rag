from dataclasses import replace

import pytest

from filings_rag.indexing import BUILD_SETTINGS, build_index
from filings_rag.retrieval import (
    Retriever,
    companies_in,
    keyword_text,
    reciprocal_rank_fusion,
    spell_out,
)
from filings_rag.schema import Chunk

CHUNKS = [
    Chunk(
        id=f"{ticker}_2025_{i:05d}",
        ticker=ticker,
        fiscal_year=2025,
        text=f"{ticker} text {i}",
        section=None if i % 3 == 0 else f"Item {i % 9 + 1}",
    )
    for ticker in ("AAPL", "MSFT")
    for i in range(15)
]


@pytest.fixture
def indexed(settings, embedder):
    """An index of CHUNKS, searched in dense mode (the hybrid tests below set their own)."""
    build_index(CHUNKS, settings, embedder)
    return replace(settings, retrieval="dense")


def test_a_chunks_own_text_finds_that_chunk_first(indexed, embedder):
    with Retriever(indexed, embedder) as retriever:
        results = retriever.search(CHUNKS[7].text, k=5)
    assert results[0].chunk == CHUNKS[7]  # rebuilt from the payload, section included
    assert results[0].score == pytest.approx(1.0)


def test_results_are_the_k_best_in_order(indexed, embedder):
    with Retriever(indexed, embedder) as retriever:
        results = retriever.search("a question", k=5)
    scores = [result.score for result in results]
    assert len(results) == 5
    assert scores == sorted(scores, reverse=True)
    assert len({result.chunk.id for result in results}) == 5


def test_k_larger_than_the_index_returns_every_chunk(indexed, embedder):
    with Retriever(indexed, embedder) as retriever:
        results = retriever.search("a question", k=100)
    assert {result.chunk.id for result in results} == {chunk.id for chunk in CHUNKS}


@pytest.mark.parametrize(("query", "k"), [("", 5), ("   ", 5), ("a question", 0)])
def test_bad_searches_are_errors(indexed, embedder, query, k):
    with Retriever(indexed, embedder) as retriever, pytest.raises(ValueError):
        retriever.search(query, k)


def test_no_index_is_an_error(settings, embedder):
    with pytest.raises(SystemExit, match="Run `filings-rag build-index` first"):
        Retriever(settings, embedder)


@pytest.mark.parametrize("key", BUILD_SETTINGS)
def test_an_index_built_with_other_settings_is_an_error(indexed, embedder, key):
    old = getattr(indexed, key)
    new = old + 1 if isinstance(old, int) else f"other-{old}"
    with pytest.raises(SystemExit, match="different settings") as error:
        Retriever(replace(indexed, **{key: new}), embedder)
    assert f"{key}: index {old!r}, config.py {new!r}" in str(error.value)


def test_closing_frees_the_index_for_a_rebuild(indexed, embedder):
    with Retriever(indexed, embedder) as retriever:
        retriever.search("a question", k=1)
    build_index(CHUNKS[:3], indexed, embedder)
    with Retriever(indexed, embedder) as retriever:
        assert len(retriever.search("a question", k=10)) == 3


# --- keyword and hybrid search -----------------------------------------------------------------

FILING_CHUNKS = [
    Chunk("AAPL_2024_00001", "AAPL", 2024, "Research and development | 2024: $31,370", "Item 8"),
    Chunk("MSFT_2024_00001", "MSFT", 2024, "Research and development | 2024: $29,510", "Item 8"),
    Chunk("AAPL_2024_00002", "AAPL", 2024, "Inventories | 2024: $7,286", "Item 8"),
    Chunk("AAPL_2024_00003", "AAPL", 2024, "The Company designs smartphones.", "Item 1"),
]


@pytest.fixture
def filings(settings, embedder):
    build_index(FILING_CHUNKS, settings, embedder)
    return settings


def test_keyword_text_starts_with_the_source_label():
    assert keyword_text(FILING_CHUNKS[0]) == (
        "Apple (AAPL) 10-K, fiscal year 2024, Item 8\nResearch and development | 2024: $31,370"
    )


def test_bm25_mode_matches_words_and_the_source_label(filings, embedder):
    with Retriever(replace(filings, retrieval="bm25"), embedder) as retriever:
        results = retriever.search("Apple research and development in fiscal 2024", k=4)
    # Both R&D rows match the words, but only Apple's label says "Apple".
    assert [r.chunk.id for r in results[:2]] == ["AAPL_2024_00001", "MSFT_2024_00001"]
    assert results[0].chunk == FILING_CHUNKS[0]


def test_bm25_mode_returns_nothing_when_no_word_matches(filings, embedder):
    with Retriever(replace(filings, retrieval="bm25"), embedder) as retriever:
        assert retriever.search("zebra", k=3) == []


def test_hybrid_puts_a_chunk_both_modes_rank_first_on_top(filings, embedder):
    # The fake embedder gives a chunk's own text a perfect dense match, and BM25 ranks it first
    # too, so it scores 1/61 from each list.
    with Retriever(replace(filings, retrieval="hybrid"), embedder) as retriever:
        results = retriever.search(FILING_CHUNKS[2].text, k=3)
    assert results[0].chunk == FILING_CHUNKS[2]
    assert results[0].score == pytest.approx(2 / 61)
    assert len({r.chunk.id for r in results}) == 3
    assert [r.score for r in results] == sorted((r.score for r in results), reverse=True)


def test_unknown_retrieval_mode_is_an_error(indexed, embedder):
    with pytest.raises(ValueError, match="dense, bm25, hybrid"):
        Retriever(replace(indexed, retrieval="fancy"), embedder)


def test_fusion_rewards_appearing_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["c", "d"]], k=60)
    assert [item for item, _ in fused] == ["c", "a", "b", "d"]
    assert dict(fused)["c"] == pytest.approx(1 / 63 + 1 / 61)


def test_fusion_ties_go_to_the_first_ranking():
    assert [item for item, _ in reciprocal_rank_fusion([["dense"], ["keyword"]])] == [
        "dense",
        "keyword",
    ]


# --- reranking ---------------------------------------------------------------------------------


class FakeReranker:
    """Scores 1.0 for a text containing `prefers`, else 0.0, and records what it read."""

    def __init__(self, prefers=None):
        self.prefers, self.calls = prefers, []

    def rerank(self, query, documents, **kwargs):
        documents = list(documents)
        self.calls.append((query, documents))
        return [float(bool(self.prefers) and self.prefers in text) for text in documents]


def reranked(settings, **overrides):
    return replace(settings, retrieval="dense", reranker="fake", **overrides)


def test_the_reranker_reorders_the_candidates_and_keeps_k(filings, embedder):
    reranker = FakeReranker(prefers="Inventories")
    with Retriever(reranked(filings, rerank_candidates=4), embedder, reranker) as retriever:
        results = retriever.search("a question", k=2)
    assert [r.chunk.id for r in results][0] == "AAPL_2024_00002"
    assert [r.score for r in results] == [1.0, 0.0]
    [(query, texts)] = reranker.calls
    assert query == "a question"
    assert sorted(texts) == sorted(keyword_text(chunk) for chunk in FILING_CHUNKS)


def test_reranking_ties_keep_the_first_stage_order(filings, embedder):
    with Retriever(replace(filings, retrieval="dense"), embedder) as retriever:
        plain = [r.chunk.id for r in retriever.search("a question", k=3)]
    with Retriever(reranked(filings), embedder, FakeReranker()) as retriever:
        assert [r.chunk.id for r in retriever.search("a question", k=3)] == plain


def test_the_reranker_reads_at_least_k_candidates(filings, embedder):
    reranker = FakeReranker()
    with Retriever(reranked(filings, rerank_candidates=1), embedder, reranker) as retriever:
        assert len(retriever.search("a question", k=3)) == 3
    assert len(reranker.calls[0][1]) == 3


def test_no_reranker_is_loaded_unless_configured(filings, embedder, monkeypatch):
    loaded = []
    monkeypatch.setattr(
        "filings_rag.retrieval.load_reranker", lambda s: loaded.append(s.reranker) or FakeReranker()
    )
    with Retriever(replace(filings, retrieval="dense"), embedder) as retriever:
        assert retriever.reranker is None
    with Retriever(reranked(filings), embedder):
        pass
    assert loaded == ["fake"]


# --- questions about several companies ---------------------------------------------------------


@pytest.mark.parametrize(
    ("question", "tickers"),
    [
        ("Did Apple or Microsoft spend more on R&D?", ["AAPL", "MSFT"]),
        ("Who had more goodwill, Microsoft or Apple?", ["MSFT", "AAPL"]),  # order of mention
        ("Which earned more, AWS or Google Cloud?", ["AMZN", "GOOGL"]),
        ("What two segments make up Google in Alphabet\u2019s report?", ["GOOGL"]),
        ("How big was NVIDIA\u2019s workforce?", ["NVDA"]),
        ("What did Microsoft pay for Nintendo?", ["MSFT"]),
        ("How much pineapple juice was sold?", []),
    ],
)
def test_companies_in_finds_the_companies_a_question_names(question, tickers):
    assert companies_in(question) == tickers


@pytest.mark.parametrize("mode", ["dense", "bm25", "hybrid"])
def test_a_ticker_restricts_the_search_to_that_company(filings, embedder, mode):
    with Retriever(replace(filings, retrieval=mode), embedder) as retriever:
        results = retriever.search("research and development", k=4, ticker="MSFT")
    assert [r.chunk.id for r in results] == ["MSFT_2024_00001"]


QUESTION = "Did Apple or Microsoft spend more on research and development in 2024?"


def test_each_company_named_gets_its_own_k_taking_turns(filings, embedder):
    with Retriever(replace(filings, retrieval="bm25"), embedder) as retriever:
        results = retriever.search(QUESTION, k=3)
    ids = [r.chunk.id for r in results]
    # Apple's 3, Microsoft's 1 (it has no more), interleaved.
    assert ids[:2] == ["AAPL_2024_00001", "MSFT_2024_00001"]
    assert sorted(ids[2:]) == ["AAPL_2024_00002", "AAPL_2024_00003"]


def test_three_companies_share_twice_k(filings, embedder, monkeypatch):
    with Retriever(replace(filings, retrieval="bm25"), embedder) as retriever:
        asked = []
        monkeypatch.setattr(
            retriever, "search", lambda q, k, ticker=None: asked.append((ticker, k)) or []
        )
        Retriever._by_company(retriever, "q", 5, ["AAPL", "MSFT", "NVDA"])
    assert asked == [("AAPL", 4), ("MSFT", 4), ("NVDA", 4)]


def test_the_company_named_first_goes_first(filings, embedder):
    question = "Did Microsoft or Apple spend more on research and development in 2024?"
    with Retriever(replace(filings, retrieval="bm25"), embedder) as retriever:
        results = retriever.search(question, k=2)
    assert [r.chunk.id for r in results][:2] == ["MSFT_2024_00001", "AAPL_2024_00001"]


def test_splitting_by_company_can_be_turned_off(filings, embedder):
    settings = replace(filings, retrieval="bm25", split_by_company=False)
    with Retriever(settings, embedder) as retriever:
        results = retriever.search(QUESTION, k=3)
        assert results == retriever._bm25(QUESTION, 3)


def test_each_company_is_reranked_on_its_own(filings, embedder):
    reranker = FakeReranker()
    with Retriever(reranked(filings), embedder, reranker) as retriever:
        retriever.search(QUESTION, k=2)
    [(_, apple), (_, microsoft)] = reranker.calls
    assert apple and all("(AAPL)" in text for text in apple)
    assert microsoft and all("(MSFT)" in text for text in microsoft)


# --- abbreviations -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("query", "spelled"),
    [
        (
            "How big was Microsoft's R&D bill?",
            "How big was Microsoft's research and development bill?",
        ),
        ("r&d in 2024", "research and development in 2024"),
        ("Apple's SG&A", "Apple's selling, general and administrative"),
        ("IPR&D impairments", "IPR&D impairments"),
        ("No abbreviations here", "No abbreviations here"),
    ],
)
def test_spell_out(query, spelled):
    assert spell_out(query) == spelled


def test_an_abbreviated_question_finds_the_spelled_out_row(filings, embedder):
    question = "Apple R&D in 2024"
    with Retriever(replace(filings, retrieval="bm25"), embedder) as retriever:
        assert retriever.search(question, k=1)[0].chunk.id == "AAPL_2024_00001"
    settings = replace(filings, retrieval="bm25", spell_out_abbreviations=False)
    with Retriever(settings, embedder) as retriever:
        assert retriever.search(question, k=1)[0].chunk.id != "AAPL_2024_00001"
