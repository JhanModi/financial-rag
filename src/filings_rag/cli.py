"""Command-line entry point: `filings-rag <command>`."""

from __future__ import annotations

import argparse
import sys
import time

from filings_rag.config import Settings, get_settings
from filings_rag.evaluation.dataset import SPLITS


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="filings-rag", description="Question answering over SEC 10-K filings."
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "-k", "--top-k", type=_positive_int, help="chunks to retrieve (default: config)"
    )

    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("download", help="download 10-K filings from SEC EDGAR into data/raw")
    commands.add_parser("build-index", help="parse, chunk and index the downloaded filings")

    search = commands.add_parser(
        "search", parents=[common], help="show the chunks retrieval finds for a question"
    )
    search.add_argument("question")

    ask = commands.add_parser("ask", parents=[common], help="answer one question")
    ask.add_argument("question")

    evaluate = commands.add_parser("eval", parents=[common], help="run the eval set, log results")
    evaluate.add_argument("--name", required=True, help="short run name, e.g. baseline")
    evaluate.add_argument("--notes", default="", help="what changed since the last run")
    evaluate.add_argument("--split", choices=SPLITS, default="dev")
    evaluate.add_argument("--limit", type=int, help="only the first N questions (smoke test)")

    commands.add_parser("report", help="print the experiments table as markdown")

    args = parser.parse_args(argv)
    question = getattr(args, "question", None)
    if question is not None and not question.strip():
        parser.error("the question is empty")
    overrides = {"top_k": args.top_k} if getattr(args, "top_k", None) else {}
    settings = get_settings(**overrides)
    try:
        _dispatch(args, settings)
    except NotImplementedError as exc:
        print(f"Not built yet: {exc}", file=sys.stderr)
        return 1
    return 0


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {number}")
    return number


def _dispatch(args: argparse.Namespace, settings: Settings) -> None:
    # Imports are inside each branch so `report` doesn't load embedding models or the API client.
    if args.command == "download":
        from filings_rag.ingest.download import download_filings

        filings = download_filings(settings)
        print(f"{len(filings)} filings in {settings.raw_dir}")
    elif args.command == "build-index":
        from filings_rag.ingest.build import build

        build(settings)
    elif args.command == "search":
        _search(settings, args.question)
    elif args.command == "ask":
        _ask(settings, args.question)
    elif args.command == "eval":
        from filings_rag.evaluation.runner import run_eval

        run_eval(settings, name=args.name, notes=args.notes, split=args.split, limit=args.limit)
    elif args.command == "report":
        from filings_rag.evaluation.report import markdown_table

        print(markdown_table(settings.results_dir / "experiments.csv"))


def _search(settings: Settings, question: str) -> None:
    """Retrieval alone, no Claude call: what the model would be shown, and how each chunk scored."""
    from filings_rag.retrieval import Retriever

    with Retriever(settings) as retriever:
        start = time.perf_counter()
        results = retriever.search(question, k=settings.top_k)
        ms = (time.perf_counter() - start) * 1000
    for rank, result in enumerate(results, start=1):
        chunk = result.chunk
        where = f"{chunk.ticker} FY{chunk.fiscal_year}"
        if chunk.section:
            where += f", {chunk.section}"
        snippet = " ".join(chunk.text.split())
        snippet = snippet if len(snippet) <= 200 else snippet[:200] + "..."
        print(f"{rank}. {result.score:.3f}  {chunk.id}  ({where})\n   {snippet}\n")
    print(f"search {ms:,.0f} ms")


def _ask(settings: Settings, question: str) -> None:
    from filings_rag.pipeline import RagPipeline

    result = RagPipeline(settings).run(question)
    answer = result.answer
    print(f"(refused) {answer.text}" if answer.refused else answer.text)

    by_id = {retrieved.chunk.id: retrieved.chunk for retrieved in result.retrieved}
    if answer.cited_chunk_ids:
        print("\nSources:")
        for chunk_id in answer.cited_chunk_ids:
            chunk = by_id.get(chunk_id)
            where = f"{chunk.ticker} FY{chunk.fiscal_year}" if chunk else "unknown"
            if chunk and chunk.section:
                where += f", {chunk.section}"
            print(f"  - {where} ({chunk_id})")
    if answer.dropped_citations:
        print(f"  (ignored citations of excerpts that don't exist: {answer.dropped_citations})")
    print(
        f"\nretrieval {result.retrieval_ms:,.0f} ms | generation {result.generation_ms:,.0f} ms"
        f" | {answer.input_tokens:,} input / {answer.output_tokens:,} output tokens"
    )


if __name__ == "__main__":
    sys.exit(main())
