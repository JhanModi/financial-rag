from dataclasses import replace

import pytest

from filings_rag.indexing import BUILD_SETTINGS, build_index
from filings_rag.retrieval import Retriever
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
    build_index(CHUNKS, settings, embedder)
    return settings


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
