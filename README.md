# Filings RAG

Ask questions about five companies' annual reports (10-K filings) and get answers that cite the
exact passage, or an honest "that isn't in the filings".

> This README doubles as the project's case study. Fill in each section as you go. The sections
> marked *TODO* are placeholders, and the "Build order" section at the end can go once you're done.

## Results

*TODO: paste the output of `filings-rag report` here. Keep every row, including the changes that
made things worse.*

| Run | Change | Hit@5 | MRR | Evidence recall | Accuracy | Correct refusals | False refusals | p50 latency |
|---|---|---|---|---|---|---|---|---|
| baseline | fixed 2,000-character chunks, dense retrieval | | | | | | | |

**Eval set:** *N* questions (fact / table / comparison / unanswerable), 30% held out.
**Final holdout score:** *TODO, scored once at the end.*

What the metrics mean:
- **Hit@k:** share of questions where a chunk containing the answer was retrieved.
- **MRR:** how high that chunk ranked (1.0 means always first).
- **Evidence recall:** share of the needed passages found. Comparison questions need all of them.
- **Accuracy:** answers graded correct against the reference answer.
- **Correct refusals / false refusals:** refusing when the filings don't have the answer (good),
  and refusing when they do (bad). Track both. Either one alone is easy to game.

## Problem

*TODO: why 10-K question answering is hard. Documents are long, key numbers sit in tables,
comparisons span companies, and years matter.*

## Architecture

```
EDGAR -> download -> HTML -> parse -> text -> chunk -> embed -> Qdrant
                                                                  |
question -> embed -> top-k chunks -> numbered excerpts -> Claude -> answer + [n] citations, or refusal
```

*TODO: update this as the design changes (hybrid search, reranking, query decomposition).*

## What I tried

*TODO: one short paragraph per experiment: what you changed, why, what moved in the table, and
what you learned. The experiments that didn't work belong here too.*

## Failure analysis

*TODO: from the `failure_type` tags in `results/runs/`, give the counts per type (parsing,
retrieval miss, ranking, generation, bad label) and one representative example of each.*

## Limitations

*TODO*

## Running it

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
copy .env.example .env
```

Then edit `.env`: set `SEC_USER_AGENT` to your name and email, which EDGAR requires. For Claude,
run `ant auth login` (or set `ANTHROPIC_API_KEY` in `.env`).

```powershell
uv run filings-rag download       # 10-Ks for AAPL, MSFT, NVDA, AMZN, GOOGL, FY2024-2025
uv run filings-rag build-index    # parse, chunk, embed, store
uv run filings-rag search "What was Microsoft's total revenue in fiscal 2025?"  # retrieval only
uv run filings-rag ask "What were NVIDIA's main risk factors in fiscal 2025?"
uv run filings-rag eval --name baseline --notes "basic parser, fixed 1500-char chunks, dense only"
uv run filings-rag report         # markdown table of every eval run
uv run pytest
```

Each eval run makes one Claude call per question. The token columns in `results/experiments.csv`
show what a run costs. For cheap iteration, try `uv run filings-rag eval --limit 10 ...` first.

## Project layout

```
src/filings_rag/
  config.py          every experiment knob, recorded with each eval run
  schema.py          Filing, Chunk, Answer, EvalQuestion
  ingest/            download.py (EDGAR), parse.py (HTML to text, sections), build.py (glue)
  chunking.py        three chunkers: fixed windows, sentences, sections
  indexing.py        embed chunks (bge-small), store in Qdrant (local, data/index/)
  retrieval.py       dense search: embed the question, closest chunks from Qdrant
  generation.py      TODO: prompt, cited answer, refusal
  llm.py             Claude API wrapper (structured output, tokens, latency)
  pipeline.py        retrieve, then generate
  evaluation/        dataset, metrics, judge (TODO), runner, report
  cli.py             the filings-rag command
data/eval/           your eval set (format in data/eval/README.md)
results/             experiments.csv plus one JSON file per run
docs/decisions.md    why each design choice was made
tests/               parse, chunking, indexing, retrieval, metrics, dataset, download, runner
```

## Build order

**Week 1: baseline, end to end.**
1. Parsing, chunking, indexing and retrieval are done. For the baseline run, set
   `parser = "basic"` and `chunker = "fixed"` in `config.py` and run `build-index`, so later
   runs can show what each upgrade bought.
2. `filings-rag search` shows what retrieval finds for a question, with no Claude call.
3. `generation.py`: prompt, citations, refusal.
4. `filings-rag ask` until answers look sane. Read `data/processed/` to see what parsing produced.
5. Write about 60 questions in `data/eval/questions.jsonl`, then run `eval --name baseline`.

**Week 2: improve, one change per eval run.** The structured parser (`parser`), sentence
and section chunking (`chunker`), chunk size, hybrid search, reranking, metadata filters,
the BGE query instruction, splitting comparison questions into sub-queries, and an answer
judge (`judge.py`). After each run, tag the wrong answers' `failure_type` in its run file
and add an entry to `docs/decisions.md`.

**Week 3: ship.** Add a UI (Streamlit or FastAPI), deploy it with rate limiting and a spend cap,
score the holdout once, and fill in this README.
