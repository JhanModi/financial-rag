"""Embed chunks and store them in a vector database.

The embedding model (bge-small via fastembed) turns each chunk into 384 numbers that capture
its meaning. Qdrant stores each vector together with the chunk's text and metadata, and later
finds the vectors closest to a question's vector. It runs in-process and saves to data/index/,
so there is no server to start. The same client code talks to a Qdrant server when deployed.
"""

from __future__ import annotations

import json
import shutil
import time
import uuid
from collections.abc import Iterable, Iterator
from itertools import islice
from typing import Any, Protocol

from qdrant_client import QdrantClient, models

from filings_rag.config import Settings
from filings_rag.schema import Chunk

UPSERT_BATCH = 256
# fastembed pads every text in a batch to the longest one, and on a CPU that wasted work costs
# more than batching saves. Measured on a Ryzen 9 5900HX: batch 1 embedded 25 chunks/s, batch
# 16 did 8, and fastembed's default of 256 about 2 (a 9-minute build instead of 2).
EMBED_BATCH = 1
# The settings that decide what is in the index. Saved next to it, so a later run can tell
# whether the index still matches config.py.
BUILD_SETTINGS = ("parser", "chunker", "chunk_size", "chunk_overlap", "embedding_model")


class Embedder(Protocol):
    """What the pipeline needs from an embedding model. fastembed's TextEmbedding fits."""

    @property
    def embedding_size(self) -> int: ...

    def passage_embed(self, texts: Iterable[str], **kwargs: Any) -> Iterable[Any]: ...

    def query_embed(self, query: str | Iterable[str], **kwargs: Any) -> Iterable[Any]: ...


def load_embedder(settings: Settings) -> Embedder:
    from fastembed import TextEmbedding  # imported here: loading it takes a few seconds

    # The first call downloads the model (about 70 MB) into data/models/.
    return TextEmbedding(settings.embedding_model, cache_dir=str(settings.models_dir))


def open_index(settings: Settings) -> QdrantClient:
    settings.index_dir.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.index_dir))


def point_id(chunk_id: str) -> str:
    """Qdrant ids must be integers or UUIDs. uuid5 gives the same UUID for the same chunk id."""
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


def build_index(chunks: list[Chunk], settings: Settings, embedder: Embedder | None = None) -> None:
    if not chunks:
        raise ValueError("No chunks to index.")
    embedder = embedder or load_embedder(settings)
    _delete_index(settings)
    client = open_index(settings)
    try:
        client.create_collection(
            settings.collection_name,
            vectors_config=models.VectorParams(
                size=embedder.embedding_size, distance=models.Distance.COSINE
            ),
        )

        start = time.perf_counter()
        vectors = embedder.passage_embed([chunk.text for chunk in chunks], batch_size=EMBED_BATCH)
        done = 0
        for batch in _batches(zip(chunks, vectors, strict=True), UPSERT_BATCH):
            points = [
                models.PointStruct(
                    id=point_id(chunk.id),
                    vector=[float(x) for x in vector],
                    payload=chunk.to_dict(),
                )
                for chunk, vector in batch
            ]
            client.upsert(settings.collection_name, points=points)
            done += len(batch)
            print(f"  embedded {done:,}/{len(chunks):,} chunks", end="\r", flush=True)
        seconds = time.perf_counter() - start
        print(f"  embedded {done:,} chunks in {seconds:.0f}s ({done / seconds:.0f} per second)")
        stored = client.count(settings.collection_name, exact=True).count
        if stored != len(chunks):
            raise RuntimeError(f"The index holds {stored:,} points, expected {len(chunks):,}.")
    finally:
        client.close()
    _save_build_info(settings, len(chunks))


def _delete_index(settings: Settings) -> None:
    """Start from an empty index every time, or chunks from an earlier experiment would stay in
    it and leak into results.

    This deletes the whole folder rather than calling delete_collection(): on Windows, Qdrant's
    local mode can't delete the collection's open database file, so the old points came back.
    """
    if not settings.index_dir.exists():
        return
    try:
        shutil.rmtree(settings.index_dir)
    except PermissionError as exc:
        raise RuntimeError(
            f"Can't replace {settings.index_dir}: another program has it open. Close it (a "
            "running `filings-rag ask`, for example) and build again."
        ) from exc


def build_info(settings: Settings) -> dict | None:
    """What the current index was built with, or None if there is no index yet."""
    path = settings.index_dir / "build.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def _save_build_info(settings: Settings, count: int) -> None:
    info = {key: getattr(settings, key) for key in BUILD_SETTINGS}
    info["chunks"] = count
    path = settings.index_dir / "build.json"
    path.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


def _batches(items: Iterable, size: int) -> Iterator[list]:
    iterator = iter(items)
    while batch := list(islice(iterator, size)):
        yield batch
