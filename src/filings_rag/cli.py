"""Command-line entry point: `filings-rag <command>`."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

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
    commands.add_parser(
        "build-facts", help="read the XBRL figures in the downloaded filings into data/facts"
    )

    search = commands.add_parser(
        "search", parents=[common], help="show the chunks retrieval finds for a question"
    )
    search.add_argument("question")

    agent = argparse.ArgumentParser(add_help=False)
    agent.add_argument(
        "--agent",
        action="store_true",
        help="route first: figures to SQL over the XBRL facts, the rest to RAG",
    )
    ask = commands.add_parser("ask", parents=[common, agent], help="answer one question")
    ask.add_argument("question")

    evaluate = commands.add_parser(
        "eval", parents=[common, agent], help="run the eval set, log results"
    )
    evaluate.add_argument("--name", required=True, help="short run name, e.g. baseline")
    evaluate.add_argument("--notes", default="", help="what changed since the last run")
    evaluate.add_argument("--split", choices=SPLITS, default="dev")
    evaluate.add_argument("--limit", type=int, help="only the first N questions (smoke test)")

    commands.add_parser("report", help="print the experiments table as markdown")

    find = commands.add_parser("find", help="find a phrase in the chunks, to copy an exact quote")
    find.add_argument("phrase")
    find.add_argument("--ticker", help="only this company, e.g. AAPL")
    find.add_argument("--year", type=int, help="only this fiscal year's filing, e.g. 2024")

    check = commands.add_parser("check-eval", help="check every evidence quote in the eval set")
    check.add_argument("--file", type=Path, help="eval file (default: data/eval/questions.jsonl)")

    check_judge = commands.add_parser(
        "check-judge", help="measure how often the answer judge agrees with hand labels"
    )
    check_judge.add_argument(
        "--file", type=Path, help="labels file (default: data/eval/judge_labels.jsonl)"
    )

    grade = commands.add_parser("grade", help="grade an earlier run's answers with the judge")
    grade.add_argument("run_file", type=Path, help="a run file in results/runs/")

    rerun = commands.add_parser(
        "rerun-errors", parents=[agent], help="run an earlier run's failed questions again"
    )
    rerun.add_argument("run_file", type=Path, help="a run file in results/runs/")

    args = parser.parse_args(argv)
    for name in ("question", "phrase"):
        text = getattr(args, name, None)
        if text is not None and not text.strip():
            parser.error(f"the {name} is empty")
    overrides = {"top_k": args.top_k} if getattr(args, "top_k", None) else {}
    if getattr(args, "agent", False):
        overrides["answerer"] = "agent"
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
    elif args.command == "build-facts":
        from filings_rag.indexing import load_embedder
        from filings_rag.xbrl import build_facts

        build_facts(settings, embedder=load_embedder(settings))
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
    elif args.command == "find":
        _find(settings, args.phrase, args.ticker, args.year)
    elif args.command == "check-eval":
        from filings_rag.evaluation.check import run_check

        if not run_check(settings, args.file):
            raise SystemExit(1)
    elif args.command == "check-judge":
        from filings_rag.evaluation.judge import run_check_judge

        run_check_judge(settings, args.file)
    elif args.command == "grade":
        from filings_rag.evaluation.runner import grade_run

        if not args.run_file.exists():
            raise SystemExit(f"No run file at {args.run_file}.")
        grade_run(settings, args.run_file)
    elif args.command == "rerun-errors":
        from filings_rag.evaluation.runner import rerun_errors

        if not args.run_file.exists():
            raise SystemExit(f"No run file at {args.run_file}.")
        rerun_errors(settings, args.run_file)


def _find(settings: Settings, phrase: str, ticker: str | None, year: int | None) -> None:
    """Where a phrase appears, matched exactly the way the eval matches evidence quotes."""
    from filings_rag.evaluation.check import (
        STRUCTURED_ONLY,
        find_in_chunks,
        load_current_chunks,
    )

    matches = find_in_chunks(phrase, load_current_chunks(settings), ticker, year)
    shown = 15
    print(f'"{phrase}" is in {len(matches)} chunks.')
    for match in matches[:shown]:
        chunk = match.chunk
        where = f"{chunk.ticker} FY{chunk.fiscal_year}"
        if chunk.section:
            where += f", {chunk.section}"
        print(f"\n  {where}  ({chunk.id})\n  {match.snippet}")
    if len(matches) > shown:
        print(f"\n  ...and {len(matches) - shown} more. Narrow it with --ticker and --year.")
    if STRUCTURED_ONLY.search(phrase):
        print(
            "\nTip: ' | ' and labels like '2024: ' come from the structured parser's tables. "
            "Quote just the figure (e.g. 31,370) so the basic parser's text matches too."
        )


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
    from filings_rag.agent import load_answerer

    result = load_answerer(settings).run(question)
    answer = result.answer
    if result.route != "rag":
        print(f"route: {result.route}")
        for step in result.steps:
            if step["tool"] == "run_sql":
                print(f"  SQL: {' '.join(str(step['arguments'].get('query', '')).split())}")
                print(f"    -> {json.dumps(step['result'])[:300]}")
            elif step["tool"] != "answer":
                print(f"  {step['tool']}: {json.dumps(step['arguments'])}")
        print()
    print(f"(refused) {answer.text}" if answer.refused else answer.text)
    if answer.unchecked_figures:
        print(f"  (figures no query returned: {', '.join(answer.unchecked_figures)})")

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
