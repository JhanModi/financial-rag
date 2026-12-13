# Filings RAG

Ask questions about five companies' annual reports (10-K filings) and get answers that cite the
exact passage, or an honest "that isn't in the filings".

**Live demo:** https://financial-rag-2e8vc6qefxp2tldftdydmk.streamlit.app/ (free hosting: it may
take a minute to wake up, and it answers 50 questions a day across all visitors).

> This README doubles as the project's case study. Fill in each section as you go. The sections
> marked *TODO* are placeholders, and the "Build order" section at the end can go once you're done.

## Results

| Run | Change | Hit@5 | MRR | Evidence recall | Accuracy | Correct refusals | False refusals | p50 latency |
|---|---|---|---|---|---|---|---|---|
| baseline | basic parser, fixed 1,500-character chunks, dense top-5, qwen3.5:4b | 34% | 0.16 | 31% | 22% | 100% | 69% | 2.4 s |
| structured-parser | structured parser (labelled table rows, no page headers), still fixed chunks | 16% | 0.12 | 16% | 19% | 100% | 72% | 2.4 s |
| sections | + section chunking (whole sentences and table rows, never crossing an Item) | 19% | 0.13 | 19% | 19% | 100% | 66% | 2.4 s |
| hybrid | + hybrid search: dense and BM25 (over source label and text), reciprocal rank fusion | 38% | 0.25 | 33% | 28% | 100% | 47% | 2.3 s |
| rerank | + reranking: a cross-encoder (jina-reranker-v1-tiny-en, CPU) rescores the top 20 hybrid candidates | 50% | 0.38 | 48% | 44% | 89% | 41% | 3.4 s |
| split-companies | + a question naming two companies gets one search per company, top 5 each (10 excerpts) | 50% | 0.41 | 52% | 50% | 89% | 31% | 3.5 s |
| spell-out | + "R&D", "SG&A" and "PP&E" spelled out in the query before searching | 59% | 0.46 | 56% | 53% | 89% | 25% | 3.6 s |
| groq-gpt-oss-20b | spell-out, answers from gpt-oss-20b on Groq's free plan (the deployed app) | 59% | 0.46 | 56% | 53% | 100% | 38% | 2 to 3 s* |
| groq-gpt-oss-120b | spell-out, answers from gpt-oss-120b on Groq's free plan | 59% | 0.46 | 56% | 53% | 100% | 28% | 2 to 3 s* |

\* Back to back, the eval hits Groq's free limit of 8,000 tokens a minute, so its own p50 is 17
s, mostly waiting. Questions spaced 20 seconds apart took 1.7 to 3.3 s, most of it the search.

Accuracy is graded by the answer judge (qwen3:8b, local), and every answer is also graded by
hand (`hand_correct` in each run file). Of the 107 hand-labelled answers, the judge passes one
wrong one (a figure with no units, "$252,665", for $252,665 million) and fails a few right
ones that recur: one for extra (true) detail, one for giving a change as "142%" instead of in
dollars, one for "$4,400 million" where the filing says "$4.4 billion". So its accuracy is
roughly a lower bound: rerank is 50% by hand, split-companies 56%, spell-out 59%. The one correct refusal lost in rerank is a flag, not a
hallucination: the answer says Microsoft didn't acquire Nintendo but doesn't mark itself a
refusal.

| Accuracy by hand | baseline | structured-parser | sections | hybrid | rerank | split-companies | spell-out | gpt-oss-20b | gpt-oss-120b |
|---|---|---|---|---|---|---|---|---|---|
| All 32 answerable | 22% | 19% | 19% | 28% | 50% | 56% | **59%** | **59%** | 56% |
| Fact (9) | 44% | 44% | 56% | 67% | 100% | 100% | 100% | 100% | 100% |
| Table (13) | 15% | 15% | 8% | 15% | 38% | 38% | 46% | 46% | 38% |
| Comparison (10) | 10% | 0% | 0% | 10% | 20% | 40% | 40% | 40% | 40% |

The two hosted models answer on the same retrieval as spell-out. gpt-oss-20b gets exactly the
same 13 questions wrong as qwen3.5:4b, and all 13 are retrieval failures (below), so a bigger
answer model can't fix them. It refuses more (38% false refusals against 25%) but states a wrong
figure once, against three times for qwen3.5:4b. gpt-oss-120b adds one wrong answer (missing units). The app uses gpt-oss-20b.

**Eval set:** 64 questions (16 fact / 19 table / 14 comparison / 15 unanswerable), 30% held out
(41 dev, 23 holdout). Scores above are on the dev split.
**Final holdout score:** *TODO, scored once at the end.*

What the metrics mean:
- **Hit@k:** share of questions where a chunk containing the answer was retrieved.
- **MRR:** how high that chunk ranked (1.0 means always first).
- **Evidence recall:** share of the needed passages found. Comparison questions need all of them.
- **Accuracy:** share of answerable questions answered correctly, graded against the reference
  answer by an LLM judge. A refusal counts as wrong, and so does an answer that says the
  excerpts don't contain the information.
- **Correct refusals / false refusals:** refusing when the filings don't have the answer (good),
  and refusing when they do (bad). Track both. Either one alone is easy to game.

## Problem

*TODO: why 10-K question answering is hard. Documents are long, key numbers sit in tables,
comparisons span companies, and years matter.*

## Architecture

```
EDGAR -> download -> HTML -> parse -> text -> chunk -> embed -> Qdrant
                                                                  |
question -> spell out R&D, SG&A, PP&E
         -> companies named? -> per company (or once): dense top 50 + BM25 top 50
         -> fuse (RRF) -> rerank top 20 (cross-encoder) -> top 5 (5 per company if two)
         -> numbered excerpts -> LLM -> answer + [n] citations, or refusal
```

## What I tried

One change per eval run, on the 41 dev questions. Accuracy is by hand; the full reasoning and
numbers for each are in `docs/decisions.md`.

**Baseline (22%).** A basic HTML-to-text parser, fixed 1,500-character chunks, dense search
for the top 5, and qwen3.5:4b. Retrieval found the evidence for only a third of the
questions, and the model refused 69% of the answerable ones, mostly because the evidence
wasn't in its excerpts.

**Structured parser (19%) and section chunking (19%): worse, and kept.** Writing each table
cell as a labelled row (`Research and development | 2025: $34,550`) and cutting chunks at
10-K Items made the text cleaner but retrieval worse: chunks full of labelled figures look
alike to the embedding model, so a few tables surfaced for many unrelated questions. I kept
both because the next step depended on them: row labels are exactly what keyword search
needs.

**Hybrid search (28%).** BM25 over the source label and text, fused with dense search by
reciprocal rank fusion. Table questions name a line item ("inventories", "operating income"),
and BM25 finds them where embeddings don't. Hit@5 doubled from the sections run.

**Answer judge and failure tags.** Before tuning further I made the score trustworthy: a local
LLM judge (qwen3:8b), checked against hand grades, then tightened until it passed no wrong
answer of 63. Tagging each wrong answer by the first stage that lost the evidence showed that
most failures were ranking: the evidence was in the top 50 but not the top 5.

**Reranker (50%).** A small cross-encoder (jina-reranker-v1-tiny-en, CPU) rescores the top 20
fused candidates. I compared five rerankers on retrieval alone first; the tiny one tied for
most accurate and was the fastest. The biggest jump of the project, for about 1 second per question.

**Per-company search (56%).** "Did Apple or Microsoft spend more?" was one search, and one
company usually took all 5 slots. Searching once per company (top 5 each) doubled comparison
accuracy. Sharing the 5 slots between companies was tried first and was worse.

**Spelled-out abbreviations (59%).** The filings say "research and development"; questions say
"R&D", which BM25 can't match and the embeddings match weakly. Expanding three common
abbreviations in the query fixed one retrieval miss outright and brought one side of two
R&D comparisons into the excerpts (both still wrong: the other side ranks too low). A small,
cheap rule, but it only covers the words I listed.

**What's left.** Of the 13 wrong answers, 11 are ranking failures and 2 are paraphrases no
search finds ("stock of goods" for inventories). Fact questions are at 100%; tables and
comparisons are where the remaining points are. Week 2 stops here, by plan: the next gains
(a larger reranker over more candidates, query rewriting) cost latency, and shipping the app
comes first.

## Failure analysis

Wrong answers out of 32 answerable dev questions, each tagged by the first pipeline stage that
lost the evidence (`failure_type` and `failure_note` in each run file).

| Failure type | hybrid | rerank | split-companies | spell-out | Example |
|---|---|---|---|---|---|
| Ranking: among the candidates (top 50 of each list), below the top 5 | 15 | 8 | 11 | 11 | googl-2025-table-02: the FY2025 balance sheet at fused rank 39, never reaching the reranker's 20 |
| Retrieval miss: in neither top-50 list | 7 | 7 | 3 | 2 | aapl-2025-table-01: "stock of goods" never matches "inventories" |
| Generation: retrieved, then misread | 1 | 1 | 0 | 0 | msft-2024-comparison-01 (rerank): both companies retrieved; used Microsoft's FY2025 figure for FY2024 |
| Parsing | 0 | 0 | 0 | 0 | every evidence quote is in some chunk |
| Bad label | 0 | 0 | 0 | 0 | |
| **Wrong in total** | **23** | **16** | **14** | **13** | |

Reranking fixed most of the ranking failures it could see; of the 8 left, 7 never reached its 20
candidates. Splitting by company turned the 4 comparison misses into ranking failures: searched
alone, each company's evidence is in its top-50 lists, but often below its top 5. Spelling out
"R&D" fixed one of the 3 misses left ("R&D bill"); the other 2 are paraphrases ("stock of
goods"). When no evidence is retrieved, the model
mostly refuses, so most false refusals are right given what it saw. With one side of a
comparison missing, though, it twice filled in a wrong figure instead. Details in
`docs/decisions.md`.

## Limitations

*TODO*

## Running it

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```powershell
uv sync
copy .env.example .env
```

Then edit `.env`: set `SEC_USER_AGENT` to your name and email, which EDGAR requires.

Answers come from an open model running on your own GPU, so they're free. Install
[Ollama](https://ollama.com/download), then download the model (3.4 GB, fits a 6 GB GPU):

```powershell
ollama pull qwen3.5:4b
```

To use Claude instead (paid API), set `LLM_PROVIDER=anthropic` and `LLM_MODEL=claude-opus-5-5`
in `.env`, then run `ant auth login` (or set `ANTHROPIC_API_KEY` in `.env`).

```powershell
uv run filings-rag download       # 10-Ks for AAPL, MSFT, NVDA, AMZN, GOOGL, FY2024-2025
uv run filings-rag build-index    # parse, chunk, embed, store
uv run filings-rag search "What was Microsoft's total revenue in fiscal 2025?"  # retrieval only
uv run filings-rag ask "What were NVIDIA's main risk factors in fiscal 2025?"
uv run filings-rag find "31,370" --ticker AAPL   # exact quotes for the eval set
uv run filings-rag check-eval    # check every eval quote against the filings
uv run filings-rag check-judge   # how often the answer judge agrees with hand grades
uv run filings-rag eval --name baseline --notes "basic parser, fixed 1500-char chunks, dense only"
uv run filings-rag report         # markdown table of every eval run
uv run filings-rag grade results/runs/<run>.json   # regrade an earlier run with the judge
uv run pytest
```

The web app, on the same settings (`.env`):

```powershell
uv run streamlit run streamlit_app.py
```

Each eval run makes one model call per question: about 2 seconds each on a laptop RTX 3060, and
free. With Claude, the token columns in `results/experiments.csv` show what a run costs. For quick
iteration, try `uv run filings-rag eval --limit 10 ...` first.

## Deploying

The app runs on [Streamlit Community Cloud](https://share.streamlit.io) (free), with answers
from [Groq](https://console.groq.com)'s free plan, since a web host can't reach your GPU. Groq
asks for no card, so there is nothing to overspend; past its limits it returns errors, which the
app shows as "try again later".

1. Create a Groq API key at https://console.groq.com/keys.
2. Push this repo to GitHub. The index (`data/index`, 17 MB) is committed; the two small models
   (about 200 MB) download on the app's first start.
3. On share.streamlit.io: Create app, pick the repo and branch, main file `streamlit_app.py`.
   Under Advanced settings, choose Python 3.12 and paste the secrets:

   ```toml
   LLM_PROVIDER = "openai"
   LLM_MODEL = "openai/gpt-oss-20b"
   LLM_API_KEY = "your Groq key"
   ```

Limits (in `config.py`): 50 questions a day across all visitors, to stay inside Groq's free
daily tokens (`APP_QUESTIONS_PER_DAY` in the secrets changes it); 10 an hour per visitor, 5
seconds apart; 300 characters a question. The counts live in memory, so a restart resets them.
The app uses about 1 GB of memory, mostly the embedding and reranking models. Free apps sleep
after 12 hours without visits and take a minute to wake.

## Project layout

```
src/filings_rag/
  config.py          every experiment knob, recorded with each eval run
  schema.py          Filing, Chunk, Answer, EvalQuestion
  ingest/            download.py (EDGAR), parse.py (HTML to text, sections), build.py (glue)
  chunking.py        three chunkers: fixed windows, sentences, sections
  indexing.py        embed chunks (bge-small), store in Qdrant (local, data/index/)
  retrieval.py       dense, BM25 or hybrid search (reciprocal rank fusion), set by `retrieval`,
                     then cross-encoder reranking, set by `reranker`
  bm25.py            keyword search: tokenizer and Okapi BM25 inverted index, plain Python
  generation.py      prompt with numbered excerpts, cited answer or refusal
  llm.py             one structured call to Ollama (local, free), an OpenAI-compatible API
                     (Groq's free plan, for the deployed app) or Claude (paid API)
  pipeline.py        retrieve, then generate
  evaluation/        dataset, metrics, quote checker, answer judge, runner, report
  cli.py             the filings-rag command
  limits.py          rate limits for the web app
streamlit_app.py     the web app
data/eval/           your eval set (format in data/eval/README.md)
results/             experiments.csv plus one JSON file per run
docs/decisions.md    why each design choice was made
tests/               every module, with fake models (no Ollama or API calls)
```

## Build order

**Week 1: baseline, end to end.**
1. Parsing, chunking, indexing, retrieval and generation are done. For the baseline run, set
   `parser = "basic"` and `chunker = "fixed"` in `config.py` and run `build-index`, so later
   runs can show what each upgrade bought.
2. `filings-rag search` shows what retrieval finds for a question, without calling the model.
3. `filings-rag ask` until answers look sane. Read `data/processed/` to see what parsing produced.
4. Write about 60 questions in `data/eval/questions.jsonl` (the workflow is in
   `data/eval/README.md`), get `check-eval` clean, then run `eval --name baseline`.

**Week 2: improve, one change per eval run.** The structured parser (`parser`), sentence
and section chunking (`chunker`), chunk size, hybrid search, reranking, metadata filters,
the BGE query instruction, a bigger answer model (`qwen3:8b`), splitting comparison questions
into sub-queries, and an answer judge (`judge.py`). After each run, tag the wrong answers' `failure_type` in its run file
and add an entry to `docs/decisions.md`.

**Week 3: ship.** Add a UI (Streamlit or FastAPI), deploy it with rate limiting and a spend cap,
score the holdout once, and fill in this README. A deployed app can't reach your GPU, so it needs
a hosted model there: compare free tiers when you get to it, since their limits change often.
