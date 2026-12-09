"""Embed chunks and store them in a vector database."""

from __future__ import annotations

from filings_rag.config import Settings
from filings_rag.schema import Chunk


def build_index(chunks: list[Chunk], settings: Settings) -> None:
    """TODO (Week 1): embed every chunk and store it in Qdrant, running locally with no server.

    Pieces you'll need:
      - fastembed.TextEmbedding(settings.embedding_model) to embed text in batches. For chunks,
        use passage_embed(); bge models expect different prefixes for passages and queries.
      - qdrant_client.QdrantClient(path=str(settings.index_dir)) for an on-disk database.
      - A collection named settings.collection_name, sized to the embedding dimension, with
        cosine distance.
      - One point per chunk: its vector, with chunk.to_dict() as the payload so search results
        carry their text and metadata.

    Qdrant point ids must be integers or UUIDs, so derive one from chunk.id (uuid.uuid5 works).
    Delete and recreate the collection on every build, or chunks from earlier experiments will
    leak into your results.
    """
    raise NotImplementedError("build_index in src/filings_rag/indexing.py")
