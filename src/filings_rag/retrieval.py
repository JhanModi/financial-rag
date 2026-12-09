"""Find the chunks most relevant to a question."""

from __future__ import annotations

from filings_rag.config import Settings
from filings_rag.schema import RetrievedChunk


class Retriever:
    def __init__(self, settings: Settings):
        self.settings = settings
        # TODO (Week 1): load the embedding model and open the Qdrant client here, once,
        # rather than on every search.

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """TODO (Week 1): return the k chunks most similar to `query`, best first.

        - Embed the query with the same model used for indexing, via query_embed().
        - Search with QdrantClient.query_points(...) and rebuild each Chunk from the payload.

        Week 2 ideas, one change per eval run:
          - Hybrid search: BM25 over load_chunks() (`uv add rank-bm25`), merged with dense
            results using reciprocal rank fusion.
          - Reranking: retrieve 20-50 candidates, rescore with a cross-encoder, keep the top k.
          - Metadata filters: detect the ticker and year in the question and filter on them.
        """
        raise NotImplementedError("Retriever.search in src/filings_rag/retrieval.py")
