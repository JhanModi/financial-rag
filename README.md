# Filings RAG

Ask questions about five companies' annual reports (10-K filings) and get answers that cite the
exact passage, or an honest "that isn't in the filings".

**Live demo:** https://financial-rag-2e8vc6qefxp2tldftdydmk.streamlit.app/ (free hosting: it may
take a minute to wake up, and it answers 50 questions a day across all visitors).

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
| **holdout** | the deployed setup (groq-gpt-oss-20b), scored once on the 23 held-out questions | 71% | 0.51 | 71% | 59% | 100% | 12% | 2 to 3 s* |
| agent-qwen | tool-using agent: SQL over the filings' XBRL figures for numbers, spell-out RAG for text; qwen3.5:4b | † | † | † | 81% | 89% | 0% | 6.1 s |
| **agent-groq-gpt-oss-20b** | the same agent with gpt-oss-20b on Groq | † | † | † | 100% | 100% | 0% | 20 s* |
| **holdout-agent** | the agent (agent-groq-gpt-oss-20b), scored once on the 23 held-out questions | † | † | † | 82% | 83% | 6% | 19 s* |

\* Back to back, the eval hits Groq's free limit of 8,000 tokens a minute, so its own p50 is 17
s (19 s on the holdout), mostly waiting. Questions spaced 20 seconds apart took 1.7 to 3.3 s, most of it the search.

† Retrieval is scored only on the questions the agent sent to the text search (mostly fact
questions), so those numbers aren't comparable with the rows above.

Accuracy is graded by the answer judge (qwen3:8b, local), and every answer is also graded by
hand (`hand_correct` in each run file). Of the 184 hand-labelled answers, the judge passes one
wrong one (a figure with no units, "$252,665", for $252,665 million) and fails a few right
ones that recur: one for extra (true) detail, one for giving a change as "142%" instead of in
dollars, one for "$4,400 million" where the filing says "$4.4 billion", and on the holdout,
three figures rounded to billions the way the filing's own text rounds them. So its accuracy is
roughly a lower bound: rerank is 50% by hand, split-companies 56%, spell-out 59%, the holdout
88%. The one correct refusal lost in rerank is a flag, not a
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

### Tool-using agent: numbers from SQL, text from RAG

Tables and comparisons were the weak spots, and the answer model did the arithmetic with
nothing checking it. The agent (`--agent`) routes each question with its first tool call:
numeric and comparison questions go to SQL over the figures tagged in the filings' inline
XBRL (12,128 facts, segments included), with the arithmetic done in the query; narrative
questions go to the RAG pipeline above, unchanged. Every figure in a SQL-based answer must
appear in a query result, or the answer is sent back once with "compute it in SQL".

| Dev, by hand | RAG, qwen3.5:4b | **Agent, qwen3.5:4b** | RAG, gpt-oss-20b | **Agent, gpt-oss-20b** |
|---|---|---|---|---|
| All 32 answerable | 59% | **88%** | 59% | **100%** |
| Table (13) | 46% | **92%** | 46% | **100%** |
| Comparison (10) | 40% | **80%** | 40% | **100%** |
| Fact (9) | 100% | 89% | 100% | 100% |
| Correct refusals (9) | 89% | 89% | 100% | 100% |
| False refusals | 25% | 0% | 38% | 0% |

- **Routing:** both models sent all 23 table and comparison questions to SQL. Of the 9 facts,
  8 went to the text search; one ("which two segments make up Google?") went to SQL, which
  gpt-oss-20b answered right and qwen3.5:4b wrong.
- **The figure check** sent back 8 answers (3 from qwen3.5:4b, 5 from gpt-oss-20b) with a
  difference worked out in the model's head. One was wrong: qwen3.5:4b's $2,078 million for
  Apple minus Microsoft R&D, which became $2,062 million once computed in SQL.
- **qwen3.5:4b's 4 misses** are all reading errors on correct data: a query without the ticker
  column, so it swapped the two companies' R&D; the FY2022 row read as FY2024; `ORDER BY
  fiscal_year DESC LIMIT 1`, which answered 2025 for a 2024 question; and a third
  "segment" (All Other) in the Google question.
- **Cost:** about 2.4 model calls a question instead of 1, and 1.5 times the input tokens
  (3,830 against 2,495 on average with gpt-oss-20b). The dev run took about 99 of Groq's 100
  free requests a day.
- **How far to trust 32 of 32:** the 95% interval is 89% to 100%. The dev set was used while
  building the agent: I checked that the facts database holds its 20 table and comparison
  figures, and tried three of its questions while fixing the prompt. On the holdout, scored
  once, it got 15 of 17 by hand (88%), the same as RAG's 15 of 17: tables 6 of 6 (RAG 5),
  comparisons 3 of 4 (3), facts 6 of 7 (7), and 5 of 6 refusals (6). It missed the
  Activision price ($3,600 million of assumed debt instead of $75.4 billion) and the R&D
  headcount (sent to text search, which refused), and gave NVIDIA's $1,007 million of
  acquisitions as the price of AMD instead of refusing. The web app still runs the RAG pipeline.

**Eval set:** 64 questions (16 fact / 19 table / 14 comparison / 15 unanswerable), 30% held out
(41 dev, 23 holdout). Scores above are on the dev split, except the holdout row.

**Final holdout score** (scored once, on the deployed setup, after tuning stopped): **88% by
hand**, 15 of the 17 answerable held-out questions (facts 7 of 7, tables 5 of 6, comparisons 3
of 4), and all 6 unanswerable ones refused. False refusals 12%. Both wrong answers are refusals
caused by ranking, the same failure as most of the dev set's: the evidence was among the top-50
candidates but not in the 5 excerpts.

That's higher than the dev set's 59%, so tuning on the dev questions didn't cost accuracy on
questions it never saw. It doesn't mean the system is 88% accurate: with 17 questions the 95%
interval is 66% to 97%, and the gap to dev could be chance (Fisher's exact test, p = 0.05).
The held-out questions also suit retrieval better. Three of its table answers come from a
sentence in Item 7 that gives the figure rounded ("Income tax expense was $11.1 billion"),
while four of the seven dev table failures are balance-sheet rows with no such sentence. (The
evidence lists only name the table figure, so Hit@5 counts those three as misses.) Across all
49 answerable questions, dev and holdout together, it's 69%.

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

A 10-K holds a company's audited figures and its own account of its risks, but finding one
answer means searching a long document, and a model answering from memory gives figures nobody
can check. The ten filings here are
47,000 to 86,000 words each (3,211 chunks in all), far too much to hand a model at once, so a
search has to find the few passages that hold the answer. Several things make that hard:

- **The numbers sit in tables.** Revenue, R&D and inventories are table rows, and plain text
  extraction loses which column a number belongs to. Once labelled, table rows look alike to
  an embedding model: in an early run, one stock-performance table came up for 7 of the 41 dev
  questions.
- **The same label means different things.** "Accounts payable" is a balance in the balance
  sheet and a change in the cash-flow statement. Asked how Apple's payables changed, both
  hosted models answered from the cash-flow rows (6,020 and 902, in millions), saying payables
  fell, when the balances show they rose from $68,960 million to $69,860 million.
- **Years are slippery.** Each company's fiscal year ends at a different time: Apple's in late
  September, Microsoft's on June 30, NVIDIA's in late January (its fiscal 2025 is mostly
  calendar 2024), Amazon's and Alphabet's on December 31. Each filing also repeats the prior
  years' figures, so Apple's FY2024 R&D appears in 8 chunks across two filings, right next to
  other years' numbers.
- **Questions don't use the filings' words.** People write "R&D" and "stock of goods"; the
  filings say "research and development" and "inventories".
- **Comparisons span companies.** "Did Apple or Microsoft spend more?" needs a passage from
  each, and a single search tends to return only one company's.

A wrong number is worse than no answer, so the system answers only from the passages it
retrieved, cites each one, and says so when they don't hold the answer. The eval measures both
sides of that: refusing when the filings lack the answer, and refusing when they have it.

## Architecture

```
EDGAR -> download -> HTML -> parse -> text -> chunk -> embed -> Qdrant
                                                                  |
question -> spell out R&D, SG&A, PP&E
         -> companies named? -> per company (or once): dense top 50 + BM25 top 50
         -> fuse (RRF) -> rerank top 20 (cross-encoder) -> top 5 (5 per company if two)
         -> numbered excerpts -> LLM -> answer + [n] citations, or refusal

With --agent (tool calling):
EDGAR HTML -> inline XBRL facts -> SQLite view `financials` (ticker, fiscal_year, segment, ...)
question -> LLM picks a tool: find_metrics / run_sql (read-only) -> answer, figures checked
                              search_filings -> the RAG pipeline above
         (a refusal or a loop over 6 turns from the SQL side falls back to RAG)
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

**Graph neighbors (tried after shipping, not adopted).** Microsoft's GraphRAG Zero links chunks
into a graph from their embeddings, with no LLM calls at indexing. I tried the idea on
retrieval alone (dev split, no answer model): before reranking, add the neighbors of each of the
20 candidates, either the chunks just before and after it in the filing or its 2 most similar
chunks by embedding. The neighbors did reach evidence no top-50 list had (msft-2025-table-02's
untitled balance-sheet row), but the reranker then left it out of the top 5. Hit@5 stayed at
59% with the adjacent chunks and rose to 62% with the similar ones; simply reranking 50
candidates, with no graph, gave 66%. Search time roughly tripled either way (1.3 s to 3.4 to
3.7 s). The bottleneck is the reranker's choice of 5, not the candidate pool, so the pipeline
stays as it is.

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

- **It gets about 3 in 10 answerable questions wrong.** 69% by hand across all 49 (59% on the
  dev set, 88% on the holdout): facts 16 of 16, tables 11 of 19, comparisons 7 of 14. 13 of the
  15 failures are ranking: the evidence is among the candidates but not in the 5 excerpts the
  model sees.
- **It refuses too often.** With gpt-oss-20b, 14 of the 49 answerable questions (29%; 38% on
  dev, 12% on the holdout) get "the excerpts don't say", each time because some of the
  evidence wasn't among its excerpts. That's the safe failure, but still a failure.
- **The eval set is small and tuned on.** 64 questions (41 dev, 23 holdout), written and
  graded by one person. With 32 answerable dev questions, one question is 3 points, and the
  95% interval around 59% is about 42% to 74%. Every change was kept because it helped those
  41 questions. The holdout, scored once at the end, came out higher (15 of 17), so there's no
  sign the tuning overfit them, but 17 questions can only catch a large drop.
- **The grades are one person's.** The accuracy quoted is by hand. The LLM judge is a check,
  not the measure: of 184 hand-labelled answers it passes one wrong one and fails a few right
  ones.
- **Narrow coverage.** Five companies, FY2024 and FY2025 10-Ks only: no quarterly reports,
  earnings calls or amendments. A new filing means `download`, `build-index` and a redeploy.
- **Some fixes are hand-written lists.** Splitting comparisons only knows the five companies'
  names and a few aliases, and only R&D, SG&A and PP&E are spelled out. Other abbreviations and
  paraphrases still miss.
- **In the web app, the model does the arithmetic.** The deployed pipeline is still RAG only, so
  differences are worked out by the answer model with nothing checking them. The agent does
  them in SQL and rejects figures that aren't in a query result, but that checks where a
  figure came from, not that the query was right: qwen3.5:4b swapped two companies' figures
  from a correct query.
- **The agent's numbers are only as good as the XBRL tags.** Figures come from the filings'
  own tags, mapped to fiscal years by period end; a metric a company doesn't tag (or tags
  under an unexpected concept) is only in the text. Its 100% is on the dev set it was built
  against; on the holdout it got 15 of 17 (88%), and two of its three misses were a real tag
  read as the wrong thing (assumed debt as an acquisition price, total acquisitions as the
  price of AMD).
- **Each question stands alone.** There is no chat history, so follow-ups ("and in 2024?") need
  the full question.
- **The public app is rate-limited and on free hosting.** 50 questions a day across all
  visitors and 10 an hour per visitor; the counts live in memory and reset on restart, and
  reloading the page starts a new visitor. Groq's 8,000 tokens a minute can make back-to-back
  questions wait up to 30 seconds, and the app sleeps after 12 hours without visits.
- **Not investment advice.** Answers can be wrong; the cited excerpts are there to be checked.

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
uv run filings-rag build-facts    # the filings' XBRL figures into SQLite, for the agent
uv run filings-rag search "What was Microsoft's total revenue in fiscal 2025?"  # retrieval only
uv run filings-rag ask "What were NVIDIA's main risk factors in fiscal 2025?"
uv run filings-rag ask --agent "Did Apple or Microsoft spend more on R&D in FY2025?"  # SQL or RAG
uv run filings-rag find "31,370" --ticker AAPL   # exact quotes for the eval set
uv run filings-rag check-eval    # check every eval quote against the filings
uv run filings-rag check-judge   # how often the answer judge agrees with hand grades
uv run filings-rag eval --name baseline --notes "basic parser, fixed 1500-char chunks, dense only"
uv run filings-rag report         # markdown table of every eval run
uv run filings-rag grade results/runs/<run>.json   # regrade an earlier run with the judge
uv run filings-rag rerun-errors results/runs/<run>.json   # retry a run's failed questions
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
  llm.py             one structured call (or a tool-calling turn) to Ollama (local, free), an
                     OpenAI-compatible API (Groq's free plan, for the deployed app) or Claude
  pipeline.py        retrieve, then generate
  xbrl.py            the filings' inline XBRL figures (with segments) into SQLite, by fiscal year
  facts.py           read-only SQL over those figures (guarded), and a search for metric names
  agent.py           tool-calling agent: SQL over the figures for numbers, the RAG pipeline for
                     text, and a check that every figure in an answer came from a query
  evaluation/        dataset, metrics, quote checker, answer judge, runner, report
  cli.py             the filings-rag command
  limits.py          rate limits for the web app
  ui.py, ui.css      the web app's page sections and look; answers rendered with escaping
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
