import zlib

import numpy as np
import pytest

from filings_rag.config import get_settings


class FakeEmbedder:
    """Deterministic random vectors, so the tests need no model download. The same text always
    gets the same vector, whether it's embedded as a passage or as a query."""

    embedding_size = 8

    def vector(self, text: str) -> np.ndarray:
        return np.random.default_rng(zlib.crc32(text.encode())).normal(size=self.embedding_size)

    def passage_embed(self, texts, **kwargs):
        return (self.vector(text) for text in texts)

    def query_embed(self, query, **kwargs):
        return iter([self.vector(query)])


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path):
    # No reranker: it's a real model download. The reranking tests turn on a fake one.
    return get_settings(root=tmp_path, reranker="")
