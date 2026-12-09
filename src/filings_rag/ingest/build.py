"""Parse, chunk and index every downloaded filing."""

from __future__ import annotations

from filings_rag.chunking import chunk_filing, save_chunks
from filings_rag.config import Settings
from filings_rag.indexing import build_index
from filings_rag.ingest.download import load_filings
from filings_rag.ingest.parse import get_parser


def build(settings: Settings) -> None:
    filings = load_filings(settings.raw_dir)
    if not filings:
        raise SystemExit("No filings in data/raw yet. Run `filings-rag download` first.")

    to_text = get_parser(settings.parser)
    print(
        f"Parser: {settings.parser}. Chunker: {settings.chunker}, {settings.chunk_size} chars"
        f" with {settings.chunk_overlap} overlap."
    )
    all_chunks = []
    for filing in filings:
        text = to_text(filing.path.read_bytes())
        # Saved so you can read exactly what the chunker sees when debugging parsing problems.
        text_path = settings.processed_dir / filing.ticker / f"{filing.fiscal_year}.txt"
        text_path.parent.mkdir(parents=True, exist_ok=True)
        text_path.write_text(text, encoding="utf-8")

        chunks = chunk_filing(
            filing, text, settings.chunk_size, settings.chunk_overlap, settings.chunker
        )
        print(
            f"{filing.ticker} FY{filing.fiscal_year}: {len(text):,} chars -> {len(chunks)} chunks"
        )
        all_chunks.extend(chunks)

    save_chunks(all_chunks, settings.chunks_path)
    build_index(all_chunks, settings)
    print(f"Indexed {len(all_chunks):,} chunks from {len(filings)} filings.")
