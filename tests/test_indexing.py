import uuid
import zlib

import numpy as np
import pytest

from filings_rag.config import get_settings
from filings_rag.indexing import UPSERT_BATCH, build_index, build_info, open_index, point_id
from filings_rag.schema import Chunk


class FakeEmbedder:
    """Deterministic random vectors, so the tests need no model download."""

    embedding_size = 8

    def vector(self, text: str) -> np.ndarray:
        return np.random.default_rng(zlib.crc32(text.encode())).normal(size=self.embedding_size)

    def passage_embed(self, texts, **kwargs):
        return (self.vector(text) for text in texts)

    def query_embed(self, query, **kwargs):
        return iter([self.vector(query)])


CHUNKS = [
    Chunk(
        id=f"NVDA_2025_{i:05d}", ticker="NVDA", fiscal_year=2025, text=f"text {i}", section="Item 7"
    )
    for i in range(UPSERT_BATCH + 44)  # more than one upsert batch
]


@pytest.fixture
def settings(tmp_path):
    return get_settings(root=tmp_path)


def count(settings) -> int:
    client = open_index(settings)
    try:
        return client.count(settings.collection_name, exact=True).count
    finally:
        client.close()


def test_every_chunk_is_stored_with_its_text_and_metadata(settings):
    build_index(CHUNKS, settings, FakeEmbedder())
    assert count(settings) == len(CHUNKS)
    client = open_index(settings)
    try:
        [record] = client.retrieve(settings.collection_name, ids=[point_id(CHUNKS[5].id)])
    finally:
        client.close()
    assert Chunk.from_dict(record.payload) == CHUNKS[5]


def test_rebuilding_replaces_the_old_index(settings):
    build_index(CHUNKS, settings, FakeEmbedder())
    build_index(CHUNKS[:10], settings, FakeEmbedder())
    assert count(settings) == 10  # nothing left over from the first build


def test_a_chunks_own_vector_finds_that_chunk_first(settings):
    embedder = FakeEmbedder()
    build_index(CHUNKS, settings, embedder)
    client = open_index(settings)
    try:
        hits = client.query_points(
            settings.collection_name, query=embedder.vector(CHUNKS[42].text).tolist(), limit=1
        ).points
    finally:
        client.close()
    assert hits[0].payload["id"] == CHUNKS[42].id
    assert hits[0].score == pytest.approx(1.0)  # cosine similarity with itself


def test_the_index_records_what_it_was_built_with(settings):
    assert build_info(settings) is None
    build_index(CHUNKS, settings, FakeEmbedder())
    info = build_info(settings)
    assert info["chunks"] == len(CHUNKS)
    assert info["chunker"] == settings.chunker
    assert info["embedding_model"] == settings.embedding_model


def test_point_ids_are_stable_uuids():
    assert point_id("NVDA_2025_00042") == point_id("NVDA_2025_00042")
    assert point_id("NVDA_2025_00042") != point_id("NVDA_2025_00043")
    uuid.UUID(point_id("NVDA_2025_00042"))  # raises if it isn't a valid UUID


def test_no_chunks_is_an_error(settings):
    with pytest.raises(ValueError, match="No chunks"):
        build_index([], settings, FakeEmbedder())
