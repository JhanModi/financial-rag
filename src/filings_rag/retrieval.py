"""Find the chunks most relevant to a question.

Dense retrieval: embed the question with the same model that embedded the chunks, then ask
Qdrant for the chunks whose vectors are closest by cosine similarity. Meaning matches, not
word matches, which is also its weak spot: exact numbers and names don't embed well.

Week 2 ideas, one change per eval run:
  - Hybrid search: BM25 over load_chunks() (`uv add rank-bm25`), merged with the dense results
    by reciprocal rank fusion.
  - Reranking: retrieve 20-50 candidates, rescore them with a cross-encoder, keep the top k.
  - Metadata filters: detect the company and year in the question, and search only those.
"""

from __future__ import annotations

from filings_rag.config import Settings
from filings_rag.indexing import BUILD_SETTINGS, Embedder, build_info, load_embedder, open_index
from filings_rag.schema import Chunk, RetrievedChunk


class Retriever:
    """Loads the embedding model and opens the index once, then serves many searches.

    Qdrant's local mode locks data/index/ while a client has it open, so close the retriever
    (or use it in a `with` block) before rebuilding the index from the same program.
    """

    def __init__(self, settings: Settings, embedder: Embedder | None = None):
        self.settings = settings
        check_index(settings)  # before the model load, so a bad index fails fast
        self.embedder = embedder or load_embedder(settings)
        self.client = open_index(settings)

    def search(self, query: str, k: int) -> list[RetrievedChunk]:
        """The k chunks most similar to `query`, best first."""
        if not query.strip():
            raise ValueError("The query is empty.")
        if k < 1:
            raise ValueError(f"k must be at least 1, got {k}.")
        [vector] = self.embedder.query_embed(query)
        hits = self.client.query_points(
            self.settings.collection_name, query=[float(x) for x in vector], limit=k
        ).points
        return [RetrievedChunk(chunk=Chunk.from_dict(hit.payload), score=hit.score) for hit in hits]

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> Retriever:
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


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
