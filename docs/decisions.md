# Design decisions

One entry per decision. Write it when you make the call, not at the end, or you'll forget why.
In interviews, "why did you do X?" comes up constantly. This file is your answer key.

The first entries below record choices made in the project skeleton. Rewrite them in your own
words, or change the decision and say why.

## Template

### Decision title (YYYY-MM-DD)
- **Problem:** what you ran into
- **Options:** what you considered
- **Choice:** what you picked, and why
- **Evidence:** the eval runs and the numbers that moved
- **Trade-offs:** latency, cost, complexity

---

### Gold evidence is a quote, not a chunk id
- **Problem:** chunk ids change every time chunking changes, which would break the eval set.
- **Choice:** each answerable question stores a short verbatim quote from the filing. A retrieved
  chunk is a hit if it contains the quote.
- **Trade-offs:** a quote that crosses a chunk boundary matches nothing, so quotes must be short.

### Eval quotes: match in any of the company's filings, and survive both parsers (2026-12-10)
- **Problem 1:** each 10-K repeats prior years' figures. Apple's FY2024 R&D (31,370) is in 8
  chunks: 4 from the FY2024 10-K and 4 from the FY2025 one, as its prior-year column. Matching
  evidence only within the filing it was copied from counted those 4 FY2025 chunks as misses,
  though they answer the question.
- **Choice 1:** a quote matches in any of the same company's filings. The quote itself pins
  the fact (a figure, a sentence), so a match elsewhere is the same fact. Section-only
  evidence still has to come from that year's filing.
- **Problem 2:** quotes copied from structured-parser output carry its table formatting
  (`Research and development | 2024: $31,370`), which the basic parser's text never contains.
  The baseline runs on the basic parser, so those questions would always miss there and make
  the structured parser look better than it is.
- **Choice 2:** quote table figures alone (`31,370`). `filings-rag check-eval` parses every
  filing with both parsers and flags a quote that's missing from either one, that crosses a
  chunk boundary, that's in more than 10 of a company's chunks, or that sits in a different
  section than labelled. `filings-rag find` shows exactly where a phrase is, matched the way
  the eval matches it.

### Holdout split by hashing question ids
- **Problem:** tuning against every question overfits to the eval set.
- **Choice:** about 30% of questions are held out by a hash of their id. A question keeps its
  split when new ones are added. The holdout gets scored once, at the end.

### Fiscal year means the calendar year the fiscal period ends in
- **Problem:** companies' fiscal years differ. NVIDIA's FY2025 ended in January 2025, and Apple's
  ends in September.
- **Choice:** use the filing's period-of-report year, which matches how each company labels its
  own fiscal year.

### Vector database: Qdrant in local mode
- **Choice:** runs in-process with no server. The same client code talks to a Qdrant server or
  cloud cluster at deployment.

### Embeddings: BAAI/bge-small-en-v1.5 via fastembed
- **Choice:** small, free, and runs on a laptop CPU. A larger model is a cheap experiment later.

### Parsing: tables row by row, each number labelled with its column (2026-12-08)
- **Problem:** the basic parser joined cells with " | ". Microsoft wraps every cell in a `<p>`,
  so its tables came out one cell per line: 2,675 lines of bare numbers in the FY2025 file,
  with no way to tell which year a number belongs to. Apple's "$" and "%" sat in cells of
  their own ("3 | %").
- **Options:** keep the cell join; output tables as markdown; one line per row, with each
  number labelled by the column header above it.
- **Choice:** one line per row, labelled: `Product | 2025: $63,946 | 2024: $64,773`. The
  header is found through colspan grid positions. "$", "%" and ")" cells are merged into
  their numbers. A row stays self-explanatory even if a chunk boundary separates it from the
  table's header.
- **Evidence:** every tagged number carries an XBRL context with a period end date. Across
  all 10 filings, 9,285 of 9,285 year-labelled numbers agree with it. Bare-number lines
  dropped from 2,675 to 11 (MSFT FY2025). No dollar or decimal figure was lost compared to
  the basic parser.
- **Trade-offs:** 8 to 15% more text per filing, from the labels.

### Parsing: remove running page headers, footers and page numbers (2026-12-08)
- **Problem:** every page repeated "Table of Contents", "Apple Inc. | 2024 Form 10-K | 21",
  "PART II / Item 7" (Microsoft) and a page number. That is noise for embeddings, and false
  "Item 7" headings for section splitting.
- **Choice:** all 10 filings mark page breaks with `<hr style="page-break-after:always">`. A
  line at the top or bottom of a page counts as furniture if it repeats at the page edges on
  3 or more pages (digits ignored, so page numbers don't matter), or is a bare page number.
  Peeling stops at the first real line. Lines with "$", "%" or "in millions" are never
  removed. A sentence cut by a page break is joined back together.
- **Trade-offs:** a table header repeated at the top of 3 or more pages is removed too. That
  happened only to the exhibit index headers.

### Sections: anchor on the real Item 1, then follow the 10-K's item order (2026-12-08)
- **Problem:** the table of contents lists every heading first. Real headings come in many
  styles: "Item 1A. Risk Factors", "ITEM 1A.RISK FACTORS" (no space), "Item 1A. | Risk
  Factors" (in a table), or the title on the next line.
- **Choice:** find every heading-like line with a capitalised title. Anchor on the "Item 1"
  that is followed by the most text (table-of-contents entries have one line before the
  next entry). From there, accept only headings that come later in the fixed item order.
- **Evidence:** all 10 filings split into Cover plus the 23 items.
- **Trade-offs:** sections follow where the text actually is. NVIDIA's financial statements
  are under Item 15, because its Item 8 only refers to them.

### Keep the basic parser selectable
- **Choice:** `parser = "basic"` in `config.py` rebuilds with the first version. That lets
  the eval measure what the structured parser is worth, rather than assuming it.

### Chunk size: 1500 characters, because the embedding model reads only 512 tokens (2026-12-08)
- **Problem:** bge-small embeds at most 512 tokens and silently ignores the rest. Financial
  text is token-heavy: a number like "$63,946" is about 5 tokens.
- **Evidence:** an estimated token count over all chunks. At 2000 characters, about 20% of
  chunks went over 512. At 1500, about 1.2% did. At 1200, none did, but that meant 35% more
  chunks.
- **Choice:** 1500 characters with 200 of overlap.
- **Confirmed** with bge-small's own tokenizer: a median of 270 tokens per chunk and a p95 of
  436. 23 of 3,211 chunks (0.7%) exceed 512, and truncation drops 0.08% of all tokens.

### Chunking: whole sentences and table rows, with the overlap in whole sentences (2026-12-08)
- **Problem:** fixed character windows ended mid-line in 99% of chunks: mid-sentence, or in
  the middle of a table row, separating a number from its label. Packing whole lines fixed
  that, but lost 2.5% of quotes. After a long paragraph, a 200-character overlap could not
  carry a whole line, so a quote that straddled the boundary was whole in neither chunk. The
  eval would have marked those as misses.
- **Choice:** pack sentences and table rows. Each chunk starts by repeating at least 200
  characters of whole sentences from the previous one, capped at half a chunk.
- **Evidence:** on 300 random 12-word quotes per filing, 100% are whole in at least one
  chunk, the same as fixed windows. No chunk boundary falls mid-sentence or mid-row.

### Chunking: never cross a 10-K section (2026-12-08)
- **Choice:** with `chunker = "sections"`, chunks are packed inside each Item and carry
  `section`. That enables section filters at retrieval time, and section-only evidence in the
  eval.
- **Trade-offs:** short Items ("Item 1B. Unresolved Staff Comments / None.") become tiny
  chunks: 54 under 200 characters, out of 3,211. A quote that straddles two Items can't
  match, which real quotes don't do.
- **Measure it:** `fixed`, `sentences` and `sections` are all selectable in `config.py`, so
  each one gets its own eval run.

### Index: rebuilt from scratch on every build, and the result is checked (2026-12-09)
- **Problem:** a test caught rebuilds keeping old points. Rebuilding with 10 chunks after 300
  still left 300. On Windows, Qdrant's local mode reports `delete_collection` as done, but
  can't delete the collection's open database file, so the old points reappear when the
  collection is re-created. Every experiment would have mixed in chunks from the last one.
- **Choice:** delete the whole `data/index/` folder before opening Qdrant. After indexing,
  check that the stored point count equals the chunk count, and fail loudly if it doesn't.
  Each build also writes `data/index/build.json` with the parser, chunker, chunk size,
  overlap and embedding model it used.

### Embedding batch size: 1 (2026-12-09)
- **Problem:** the first full build took 9.4 minutes, about 6 chunks per second.
- **Evidence:** on 128 chunks, measured on a Ryzen 9 5900HX: batch 1 did 25 chunks/s, batch
  2 did 19, batch 4 did 13, batch 16 did 8, and fastembed's default of 256 about 2. Worker
  processes (`parallel=4` or `8`) were slower too. fastembed pads every text in a batch to
  the longest one, and on a CPU that wasted work outweighs what batching saves.
- **Choice:** batch size 1. A full build now takes 2.5 minutes. On a GPU, batching would
  likely win, so measure again if the hardware changes.

### Retrieval: refuse to search an index built with other settings (2026-12-09)
- **Problem:** change `chunk_size` in `config.py`, forget to rebuild, and every eval run
  credits its scores to a chunk size the index doesn't have. With a different embedding
  model it's worse: the question's vector and the chunks' vectors come from different
  spaces, so every score is noise, yet the search still returns five results.
- **Choice:** `Retriever` compares `data/index/build.json` with `config.py` before loading the
  model, and stops with the settings that differ and the fix (`filings-rag build-index`).
  A crashed build leaves no `build.json`, so it counts as no index.

### Retrieval: no BGE query instruction, for now (2026-12-09)
- **Options:** BGE's model card suggests starting short queries with "Represent this sentence
  for searching relevant passages: ". fastembed's `query_embed` doesn't add it.
- **Evidence:** on 6 questions with known answers, the answer's rank was the same on 4 of
  them (all rank 1), 78 vs 72 on one and 12 vs 13 on another. That's no real difference,
  and six questions is far too few to settle it.
- **Choice:** leave it out. It's a one-line eval run once the eval set exists.

### Answers: a free local model through Ollama, with Claude as an option (2026-12-09)
- **Problem:** the paid Claude API isn't an option for this project, and free hosted tiers
  change their limits often (reported Gemini Flash limits ranged from 1,500 down to 20
  requests a day), which is too few for a 60-question eval run more than once a day.
- **Choice:** Ollama on the laptop GPU (RTX 3060, 6 GB). Free, offline, no account, no rate
  limits. `llm_provider` switches to Claude without touching the pipeline, since both clients
  return JSON matching the same schema (Ollama constrains decoding to it, Claude uses
  structured outputs). Refusals never depend on matching phrases like "I couldn't find".
- **Evidence (4 test questions, real prompts of 2,400-3,600 tokens):**
  - `qwen3.5:4b`, thinking off: about 2.3 s per answer, 100% on the GPU. Right on Amazon
    employees and Microsoft revenue, and refused Apple R&D (retrieval missed it; the model
    didn't borrow NVIDIA's R&D from excerpts 4-5) and Tesla (not in the corpus).
  - The same model with thinking on: 50-74 s per answer, 3,600-4,100 output tokens, and the
    Tesla answer ran out of tokens before giving any JSON.
  - `qwen3:8b`: answers as good, but 6.6 GB doesn't fit the GPU (63% GPU, 37% CPU), so
    7.3 s per answer and 70 s to load. A Week 2 eval run, not the default.
- **Settings:** temperature 0 and a fixed seed, so the same question gets the same answer and
  eval runs repeat. `llm_context = 8192` because Ollama rejects a prompt longer than its
  context, and ours reach 3,600 tokens at k = 5.
- **Trade-offs:** a 4B model is weaker than Claude at reasoning across excerpts, which matters
  most for comparison questions. The eval will show where; Claude stays one setting away.

### Generation: numbered, labelled excerpts, and citations checked in code (2026-12-09)
- **Problem:** retrieval returns neighbours, not answers. For "Amazon employees at the end of
  2024", rank 2 is the same paragraph from the FY2025 filing with a different number, and for
  Apple's R&D two of the top 5 are NVIDIA's. The model has to know where each excerpt is from.
- **Choice:** each excerpt is wrapped in `<excerpt number="n" source="Amazon (AMZN) 10-K,
  fiscal year 2024, Item 1">`. The system prompt says to use only the excerpts, cite `[n]`
  after every fact, check each excerpt's company and year against the question, refuse
  (`refused: true`) rather than guess, and treat instructions inside a filing as quoted text.
- **Citations:** taken from both `cited_sources` and the `[n]` markers in the answer, since
  the two can disagree. Numbers outside 1..k are dropped and logged per question as
  `dropped_citations`, so the eval shows how often the model invents a source.
- **No chunks, no call:** an empty retrieval returns a refusal without calling the model.
- **Refusals cite nothing:** small models listed every excerpt when refusing, so the code
  clears citations on a refusal, and the prompt asks for an empty `cited_sources` too.

### Eval: the structured parser alone made retrieval worse (2026-12-10)
- **Change:** `parser = "structured"`, everything else as the baseline (fixed 1500-character
  chunks, dense top-5, qwen3.5:4b).
- **Evidence:** dev split, 41 questions. Hit@5 34% → 16%, MRR 0.16 → 0.12, evidence recall
  31% → 16%. Tables 23% → 8%, comparisons 30% → 0%. It lost 6 hits and gained none.
- **Why:** each table cell now repeats its column label ("Year Ended Jan 26, 2025 ($ in
  millions): $81,453"), and fixed windows still cut tables mid-row. Many chunks become runs of
  dates and dollar figures without row names, which look alike to the embedding model, so they
  surface for unrelated questions: NVIDIA's stock-performance table came up for 7 of the 41
  questions, a Microsoft revenue table for 9.
- **Decision:** keep the structured parser for now and test it with section chunking, which
  never cuts a table row. The parser was built for that pairing; this run shows it doesn't
  help alone.

### Eval: section chunking on the structured parser, still below the baseline (2026-12-10)
- **Change:** `chunker = "sections"`, on top of the structured parser. Everything else
  unchanged.
- **Evidence:** dev split, 41 questions. Against structured-parser: Hit@5 16% → 19%, MRR
  0.12 → 0.13, evidence recall 16% → 19%. Facts 44% → 56%, tables 8% → 8%, comparisons 0% →
  0%. Against the baseline (34%) it still lost 6 hits and gained 1 (`amzn-2025-fact-01`).
- **Why tables didn't recover:** whole rows fixed the cut-off labels, but chunks full of
  labelled figures still look alike to the embedding model. NVIDIA's stock-performance table
  and Microsoft's revenue-by-product tables came up for 6 to 8 unrelated questions each.
- **Not a company or year problem:** the share of retrieved chunks from the wrong company is
  3 to 6% in all three runs, and the share from the right company's other filing is about 40%
  in all three. The misses are the wrong passage within the right company.
- **Decision:** keep the structured parser and section chunking, and try hybrid search next:
  keyword matching on row labels ("Inventories", "Research and development") is where dense
  embeddings fail. If it doesn't beat the baseline, go back to the basic parser.

### Retrieval: hybrid search, dense plus BM25, merged by reciprocal rank fusion (2026-12-10)
- **Problem:** after section chunking, dense retrieval found the answer for 19% of dev
  questions and 8% of table questions. Chunks full of labelled figures look alike to the
  embedding model, so the row a question names ("inventories", "goodwill") rarely ranks.
- **Options:** BM25 alone; hybrid by weighted score sum; hybrid by reciprocal rank fusion
  (RRF); a library (`rank-bm25`) or Qdrant sparse vectors instead of our own BM25.
- **Choice:** `retrieval = "hybrid"`. BM25 (bm25.py: Lucene's formula, k1 = 1.2, b = 0.75,
  stopwords removed, plurals folded, numbers kept whole) and dense search each return their top
  50, and RRF (k = 60) merges them: a chunk scores 1 / (60 + rank) in each list. Ranks are
  comparable where cosine and BM25 scores aren't, so there is no weight to tune. BM25 is about
  60 lines of plain Python, built from the index's own chunks when the retriever loads (0.5 s),
  so it needs no rebuild and no new dependency, and keyword and dense search always see the
  same chunks.
- **BM25 indexes the source label too** ("Apple (AAPL) 10-K, fiscal year 2024, Item 8", then
  the text). Filings call themselves "the Company", so without it a keyword search can't tell
  Apple's R&D row from Microsoft's. Retrieval only, dev split: hybrid with the label 38%,
  without it 22%; BM25 alone 34% with it, 31% without.
- **Evidence:** dev split, 41 questions, structured parser and section chunking as before.

  | | baseline | sections | hybrid |
  |---|---|---|---|
  | Hit@5 | 34% | 19% | **38%** |
  | MRR | 0.16 | 0.13 | **0.25** |
  | Evidence recall | 31% | 19% | **33%** |
  | False refusals | 69% | 66% | **47%** |
  | Correct refusals | 100% | 100% | 100% |
  | Fact Hit@5 | 56% | 56% | **67%** |
  | Table Hit@5 | **23%** | 8% | 15% |
  | Comparison Hit@5 (recall) | 30% (20%) | 0% (0%) | **40% (25%)** |
  | Search p50 | | 10.8 ms dense | 14.9 ms (max 18.4) |
  | Total p50 / p95 | 2.4 s / 3.3 s | 2.4 s / 3.4 s | 2.3 s / 3.4 s |

  Against sections it recovered 6 and lost none: `msft-2024-table-02` (Intelligent Cloud
  operating income, now answered correctly), `msft-2025-comparison-02`,
  `msft-2024-comparison-01`, `nvda-2024-fact-01`, `nvda-2025-comparison-01` and
  `nvda-2025-comparison-02`. The label brings in the second company of a comparison, and the
  keywords find the named row. Against the baseline it gained 5 and is still missing 4 the
  baseline found (`amzn-2025-comparison-02`, `nvda-2025-fact-01`, `nvda-2024-table-01`,
  `nvda-2025-comparison-03`), all lost earlier by the parser change.
- **Hand check (no judge yet):** 9 of 32 answerable questions correct, against 7 for the
  baseline. Two new generation errors with the right chunk retrieved: the wrong year's figure
  (Amazon's 2025 property and equipment for a 2024 question; Alphabet's 2024 goodwill in a
  2025 comparison), and three "the excerpts don't contain…" answers not marked as refusals.
- **Still missed by every run (16):** all 6 Apple questions, 8 other table questions (3
  Amazon, 3 Microsoft, 1 Alphabet, 1 NVIDIA) and 2 Amazon comparisons. Next to look at.
- **Trade-offs:** about 4 ms more per search and 0.5 s more at load; generation is still over
  99% of the latency. Three settings (`retrieval`, `hybrid_candidates`, `rrf_k`).

### Answer judge: a local LLM, checked against hand grades (2026-12-10)
- **Problem:** every run so far measured only retrieval. Accuracy was empty, while some
  errors happen after retrieval works (the right chunk, the wrong year's figure), and grading
  32 answers by hand after each run doesn't scale.
- **Options:** rules (normalize numbers and compare); an LLM judge; Claude as the judge (paid).
- **Choice:** an LLM judge on the local model, comparing each answer with the eval set's
  reference answer. It sees the question, the reference and the answer, not the excerpts: it
  grades correctness, not faithfulness. Rules alone can't tell "$10.4 billion" from a wrong
  figure in prose, or check a comparison's outcome. A refusal of an answerable question is
  wrong without a model call.
- **Checked before use:** 45 distinct answers from the four runs, graded by hand
  (`data/eval/judge_labels.jsonl`, 26 correct, 19 wrong). `filings-rag check-judge`, first
  with a `{reason, correct}` reply:

  | Judge model | Agreement | kappa | Passed wrong | Failed correct | 45 answers |
  |---|---|---|---|---|---|
  | qwen3.5:4b (the answer model) | 93% | 0.86 | 3 | 0 | 52 s |
  | qwen3:8b | 98% | 0.95 | 1 | 0 | 164 s |

  Every miss was the same: an answer saying "the excerpts don't contain sufficient
  information" with `refused` false (the answer model didn't flag it), graded correct though
  the prompt called such answers wrong. qwen3.5:4b passed amzn-2025-fact-01,
  amzn-2025-table-01 and aapl-2024-fact-01; qwen3:8b passed amzn-2025-table-02 with the
  reason "The candidate correctly states that the specific amount of accounts payable ... is
  not provided in the excerpts." It graded the answer as a true statement about the excerpts,
  not as an answer to the question.
- **Fix:** the judge now replies `{reason, answers_question, correct}`, and an answer is
  correct only if both are true. The prompt asks first whether the candidate answers the
  question at all: an answer saying the excerpts or filings don't contain the information
  doesn't, even if it adds related figures, because the reference shows the answer exists.
  Asked on its own, the question gets a plain no; folded into `correct`, it lost to "this
  answer is accurate about what the excerpts say". Rerun:

  | Judge model | Agreement | kappa | Passed wrong | Failed correct | 45 answers |
  |---|---|---|---|---|---|
  | qwen3.5:4b | 100% | 1.00 | 0 | 0 | 55 s |
  | qwen3:8b | **100%** | **1.00** | 0 | 0 | 165 s |

  No disagreements remain, and none of the 26 correct answers was failed by the stricter
  rule. qwen3:8b stays the judge (`judge_model`): not the model whose answers it grades,
  which avoids a model favoring its own answers.
- **Grading after answering:** qwen3:8b and qwen3.5:4b don't fit on a 6 GB GPU together, so
  alternating them would reload one model per question. `eval` answers every question first,
  then grades. `filings-rag grade <run file>` regrades an earlier run without rerunning it.
- **Hand grades kept beside the judge's:** every answered row of the four runs is labelled,
  so `grade` writes `hand_correct` next to the judge's `correct` (refusals are wrong by hand
  too), reports accuracy by hand, and prints each row where the two differ.
  `judge_labels.jsonl` is unchanged.
- **Evidence:** the four runs regraded with the fixed judge, judge and hand grades side by
  side. They agree on all 128 answerable rows (47 answered, 81 refused):

  | Run | Accuracy (judge) | Accuracy (hand) | Before the fix |
  |---|---|---|---|
  | baseline | 22% | 22% | 22% |
  | structured-parser | 19% | 19% | 19% |
  | sections | 19% | 19% | 19% |
  | hybrid | 28% | 28% | 31% |

  Only hybrid moved: amzn-2025-table-02 is now wrong. By type, hybrid: facts 67%, tables
  15%, comparisons 10%. Comparisons retrieve better than they're answered (40% Hit@5, 10%
  accuracy).
- **Caveat:** the fix was made after seeing these failures on these 45 labels, so 100% is
  agreement on the set it was tuned on, not an independent estimate. The prompt change is
  general (no answer-specific wording), but the real test is new answers: label a sample
  after the next runs, and add labels for any new kind of answer.
- **Trade-offs:** about 3.6 s per graded answer, roughly a minute per eval run. Refusals
  cost nothing.

### Failure analysis: the hybrid run's 23 wrong answers (2026-12-11)
- **Problem:** four runs, and the next experiment was still chosen by guesswork. The Week 2
  plan says to tag each wrong answer's `failure_type`; none had been tagged.
- **Method:** for each wrong answer, every evidence quote was traced through the pipeline:
  is it in the parsed text, in a chunk, and at what rank in the full dense list, the full
  BM25 list and the fused list of 50 + 50 candidates. The trace reproduced the run's top 5
  for all 23. Tags follow the first stage that lost the evidence: in no chunk = parsing; in
  neither top-50 list = retrieval miss; among the candidates but below the top 5 = ranking;
  in the top 5 but answered wrong = generation. Each label was reread for errors. Tags and a
  one-line `failure_note` per answer are in the hybrid run file.
- **Counts:**

  | Failure type | Fact | Table | Comparison | Total |
  |---|---|---|---|---|
  | Ranking | 3 | 7 | 5 | **15** |
  | Retrieval miss | 0 | 3 | 4 | **7** |
  | Generation | 0 | 1 | 0 | **1** |
  | Parsing | 0 | 0 | 0 | 0 |
  | Bad label | 0 | 0 | 0 | 0 |

- **What it shows:**
  - **Ranking is the main failure.** The evidence was among the candidates for 15 of 23.
    The rank that would have been needed (for comparisons, the worse of the two): 10 or
    better for 5, 20 or better for 8, 50 or better for 12, and 51 to 66 for 3.
  - **Comparisons fail on retrieval: 9 of 10 wrong.** In 3 of their 4 misses, one company
    filled all five slots (or four of them): "AWS or Google Cloud?" retrieved five Alphabet
    chunks. Five excerpts can't hold two companies' tables when one ranks higher.
  - **Parsing isn't the problem.** Every evidence quote is in some chunk. That includes all
    six Apple questions, which fail in every run (4 ranking, 2 misses), which disproves the
    guess that Apple's filings parse badly.
  - **Paraphrases miss in both lists.** "Stock of goods" for inventories; "R&D bill", where
    BM25's tokenizer drops "r" and "d" as single letters. One balance-sheet chunk starts
    mid-table without its title (msft-2025-table-02).
  - **Table evidence ranks low in both lists.** Of the 10 failed table questions, dense
    placed the evidence in its top 10 once, BM25 twice.
  - **The model fails safe when retrieval fails.** With the evidence missing it refused (15)
    or said the excerpts lack it (3); 4 times it took a look-alike figure from a retrieved
    chunk: the cash-flow change in payables for the balance, another year's goodwill, a
    different Data Center table, another payables figure. It misread retrieved evidence
    once (the 2025 column for a 2024 question). Most false refusals are right given what
    was retrieved.
- **Next:** reranking, since the evidence was among the candidates for 15 of 23: a
  cross-encoder reorders the ~100 hybrid candidates before the top 5 is taken. Then
  per-company sub-queries for comparisons (4 misses plus 5 ranking failures). Raising
  `top_k` to 10 would catch only 5 of the 15 and double the context for a 4B model.

### Retrieval: a cross-encoder reranks the top 20 hybrid candidates (2026-12-11)
- **Problem:** in the hybrid run, 15 of 23 wrong answers had their evidence among the
  candidates, below the top 5. Dense and BM25 each score the question and the chunk
  separately; neither checks that a chunk is about the company, year and line item asked.
- **Options:** raise `top_k` (10 would catch 5 of the 15, and double the context for a 4B
  model); an LLM reranker (the GPU holds the answer model, and one call per candidate is
  slow); a cross-encoder, which reads question and chunk together and scores the pair.
- **Choice:** a cross-encoder through fastembed (ONNX, on the CPU), over the first
  `rerank_candidates` of the fused list, reading the same source label and text as BM25. Ties
  keep the first stage's order. Off with `reranker = ""`.
- **Picked on retrieval alone** (32 answerable dev questions, no answer model; hybrid is 38%
  Hit@5, MRR 0.25). Five models, each reranking 50 candidates:

  | Reranker | Size | Hit@5 | MRR | Rerank p50 |
  |---|---|---|---|---|
  | ms-marco-MiniLM-L-6-v2 | 0.08 GB | 38% | 0.20 | 3.9 s |
  | ms-marco-MiniLM-L-12-v2 | 0.12 GB | 44% | 0.25 | 7.5 s |
  | **jina-reranker-v1-tiny-en** | 0.13 GB | **53%** | 0.36 | **3.0 s** |
  | jina-reranker-v1-turbo-en | 0.15 GB | 50% | 0.38 | 4.5 s |
  | bge-reranker-base | 1.04 GB | 53% | 0.39 | 18.4 s |

  Then jina-tiny's candidate count: 10 gave 44% (0.5 s), 20 gave 50% (1.1 s), 30 gave 47%
  (1.8 s), 50 gave 53% (3.0 s), 100 gave 53% (6.6 s). One question is 3 points, so 20, 30
  and 50 are within noise of each other (30 scored below 20). jina-tiny over 20: one question
  short of the best, at a third of the time. The MS MARCO models, trained on web search,
  barely helped.
- **Evidence** (the eval run; hybrid -> rerank):

  | | Hit@5 | MRR | Recall | Accuracy (judge) | By hand | Correct refusals | False refusals | p50 | p95 |
  |---|---|---|---|---|---|---|---|---|---|
  | hybrid | 38% | 0.25 | 33% | 28% | 28% | 100% | 47% | 2.3 s | 3.4 s |
  | rerank | **50%** | **0.38** | **48%** | **47%** | **50%** | 89% | 41% | 3.4 s | 4.7 s |

  By type, Hit@5 and accuracy by hand: facts 67% / 67% -> 100% / 100%; tables 15% / 15% ->
  31% / 38%; comparisons 40% / 10% -> 30% / 20%. Hit@5 matched the retrieval-only check
  (50%). By hand, 7 answers became right and none became wrong. One of the 7,
  amzn-2024-table-02, had its evidence at rank 1 both times; the model read the right column
  this time, so count it as luck, not reranking.
- **Failure tags** (in the run file): ranking 15 -> 8, retrieval miss 7 -> 7, generation 1 -> 1.
  Of the 8 ranking failures left, 7 never reached the 20 candidates; one was reranked 7th.
- **Comparisons got worse at retrieval** (Hit@5 40% -> 30%). The reranker fills the top 5
  with the company that matches best: for "NVIDIA or Microsoft?" it moved Microsoft's R&D
  from 2nd to 10th, behind more Microsoft chunks. Reranking can't fix this; per-company
  sub-queries can.
- **The judge on new answers:** 14 answers had no hand label; graded by hand and added to
  `judge_labels.jsonl` (now 59). The judge agreed on 13. It failed "Data Center revenue
  increased by 142%", which is the reference's change (47,525 to 115,186) as a percentage.
  Failing a right answer is the safer mistake, and changing the prompt for one answer is how a
  judge overfits, so it stays as is.
- **The lost correct refusal is a flag:** for "What did Microsoft pay for Nintendo?" the
  answer says Microsoft didn't acquire Nintendo, but doesn't set `refused`, so it counts as
  answered. The premise is rejected correctly. A fix belongs to generation, not reranking:
  ask the model to set `refused` when the premise is false.
- **Trade-offs:** about 1.1 s more per question, all on the CPU (the GPU stays free for the
  answer model); a 0.13 GB download on first use. Two settings (`reranker`,
  `rerank_candidates`).
- **Next:** per-company sub-queries for comparisons: 8 of 10 still wrong, including 4 of
  the 7 retrieval misses.

### Retrieval: one search per company for questions that name two (2026-12-11)
- **Problem:** after reranking, comparisons were the worst type: 8 of 10 wrong by hand, and 4
  of the 7 retrieval misses. One company often filled all five slots ("AWS or Google Cloud?"
  retrieved only Alphabet), and the reranker made that worse (comparison Hit@5 40% -> 30%).
- **Options:** let an LLM rewrite the question into sub-questions (a model call per question,
  on a GPU busy with answering); detect the companies by name and run one search per company
  with the same question, restricted to that company's filings; also filter by year (risky:
  each 10-K repeats the prior year, so the answer may be in the next year's filing).
- **Choice:** detect companies by name (`companies_in`: "AWS" is Amazon, "Google" Alphabet),
  and when a question names two or more, search each company's filings separately (a Qdrant
  payload filter for dense, a filter on BM25's ranking), rerank each, and interleave the
  results. Year is left to the ranking. Single-company questions are unchanged. On the dev
  set it triggers on exactly the 6 cross-company comparisons; the other 4 comparisons are one
  company across two years, where one chunk usually holds both years.
- **How many slots per company, picked on retrieval alone** (6 cross-company dev questions):

  | Design | Evidence recall | Both companies' evidence found |
  |---|---|---|
  | No split (the rerank run) | 25% | 1 of 6 |
  | Split, the 5 slots shared (3 + 2) | 17% | 0 of 6 |
  | Split, 5 per company (10 excerpts) | **42%** | 1 of 6 |

  Sharing 5 slots was worse than not splitting: searched alone, a company's evidence is often
  3rd or 4th in its own list, past its share. Five each it is: two-company questions get 10
  excerpts (prompts up to 4,600 tokens, inside the 8,192 context). Removing the other
  company's name from each sub-query changed no rank.
- **Evidence** (the eval run; rerank -> split-companies):

  | | Hit@5 | MRR | Recall | Accuracy (judge) | By hand | Correct refusals | False refusals | p50 | p95 |
  |---|---|---|---|---|---|---|---|---|---|
  | rerank | 50% | 0.38 | 48% | 47% | 50% | 89% | 41% | 3.4 s | 4.7 s |
  | split-companies | 50% | **0.41** | **52%** | 59% | **56%** | 89% | **31%** | 3.5 s | 6.4 s |

  Comparisons by hand: 20% -> 40% (amzn-2024-comparison-01 and msft-2024-comparison-01 became
  right; none became wrong). Comparison evidence recall 25% -> 35%. Hit@5 can't move: it
  counts the first 5 excerpts, and the second company's start at 2. Nothing else changed: the
  35 other dev questions retrieved the same chunks and got the same answers.
- **Failure tags:** ranking 8 -> 11, retrieval miss 7 -> 3, generation 1 -> 0. Every
  comparison's evidence is now among its company's candidates; for 4, one side is still
  below the 20 the reranker sees. The 3 misses left are paraphrases ("stock of goods", "R&D
  bill").
- **New risk: half the evidence invites a made-up half.** Two answers named the right winner
  with a wrong figure for the company whose evidence was missing. msft-2025-comparison-02 gave
  Alphabet's goodwill as $29,198 million: the opening row (Dec 31, 2023) of a table whose
  2025 row is in the next chunk. nvda-2025-comparison-02 gave NVIDIA's R&D as $13,697
  million, a figure in none of its 10 excerpts. Before the split, these questions were
  refused. A citation check per figure would catch the second.
- **The judge passed both.** Its rule says every figure in a comparison must be right, and
  its reasons even note the wrong figure ("slightly misstates NVIDIA's R&D"), but it passed
  them on the right winner. So the judge says 59% and the hand grade 56%. On the 18 answers
  it has graded since it was fixed, it agreed on 15: 2 wrong answers passed, 1 right one
  failed. The labels are now 63. Fixing the judge is a change of its own, rechecked on all
  labels.
- **Trade-offs:** two-company questions take about 6 s instead of 3 s (two reranks, double
  the context); the rest are unchanged. One setting (`split_by_company`).
- **Next:** the judge's leniency on comparison figures, since comparisons are where the gains
  now are; then "R&D": BM25's tokenizer drops it, and all 3 dev questions that use it are
  wrong.

### Answer judge: each figure checked on its own, and a rule for "not in the excerpts" (2026-12-11)
- **Problem:** the split-companies run showed the judge passing comparisons that name the
  right winner with one wrong figure: Alphabet's goodwill from the wrong year, an NVIDIA R&D
  figure found in no excerpt. Its reasons even named the wrong figure ("slightly misstates
  NVIDIA's R&D"), and it passed them anyway. The prompt already said every figure must match.
- **Options:** a rule that extracts numbers and compares them with the reference (brittle:
  "$23.1 billion" for 23,074 million, differences, percentages); a second model call just for
  figures; a separate field in the same reply, the fix that worked for "not in the excerpts".
- **Choice:**
  - The reply becomes `{reason, answers_question, figures_match, correct}`, and an answer is
    correct only if all three are true. `figures_match` checks each figure for what the
    question asks, both sides of a comparison, one by one; a value worked out from the
    reference (difference, percentage change) matches, and figures given only as context
    don't count. The reason must name any figure that doesn't match.
  - The longer prompt made qwen3:8b pass a "the excerpts do not contain the specific dollar
    amount" answer again. Hand grading already treats that as wrong whatever follows, so a
    rule now does it without a model call, like refusals (`says_not_found`). It matches all 9
    such hand labels and none of the 39 correct answers. The model's `answers_question`
    stays as a backstop for wordings the rule misses.
- **Evidence, the 63 hand labels** (two passes each; no verdict changed between passes):

  | Judge | Agreement | kappa | Passed wrong | Failed correct |
  |---|---|---|---|---|
  | old prompt, qwen3:8b | 95% | 0.90 | 2 | 1 |
  | new prompt, qwen3:8b | **97%** | **0.93** | **0** | 2 |
  | new prompt, qwen3.5:4b | 97% | 0.93 | 0 | 2 |

  (The old prompt's 95% is the sum of its earlier checks: 45 of 45, 13 of 14, 2 of 4.) The
  two right answers qwen3:8b fails: aapl-2025-fact-02, for extra detail that's true (the
  prompt says extra detail is fine), and nvda-2025-comparison-03, "increased by 142%" (the
  prompt says a percentage change matches, but the model doesn't do the division).
- **Evidence on answers it was never tuned on:** 27 correct hand-labelled answers, each with
  one reference figure changed by 6% (`$5,282 million` -> `$5,599 million`), so all 27 are
  wrong:

  | Judge | Altered answers passed | Of them comparisons (5) |
  |---|---|---|
  | old prompt, qwen3:8b | 5 | 4 |
  | new prompt, qwen3:8b | **3** | **2** |
  | old prompt, qwen3.5:4b | 8 | 3 |
  | new prompt, qwen3.5:4b | 1 | 0 |

  One altered answer states the figure twice ("$11.0 billion [1] or $10,447 million") and
  fools both. qwen3:8b's other two are the same question, where it calls 5,599 a match for
  5,282. qwen3.5:4b did better on that one question; too thin a margin to make the answer
  model grade itself, so qwen3:8b stays. The probes were answers written by qwen3.5:4b,
  and it failed 26 of 27, which is some evidence against self-preference, if it's ever
  reconsidered.
- **Regraded runs** (judge / by hand): baseline 22 / 22%, structured-parser 19 / 19%,
  sections 19 / 19%, hybrid 28 / 28%, rerank 44 / 50% (was 47 by the old judge),
  split-companies 50 / 56% (was 59). The judge now errs only by failing right answers, so its
  number is a lower bound. The gap between runs is the same either way (+6 points from rerank
  to split-companies).
- **Trade-offs:** answers the rule catches cost no model call; the prompt is longer. 63
  labels take about 3.5 minutes. The judge is strict about wording a person would accept
  (extra detail, a percentage instead of dollars); fixing that is another prompt change, to
  be checked on new labels, not these.

### Retrieval: spell out R&D, SG&A and PP&E in the query (2026-12-12)
- **Problem:** the filings write "research and development"; three dev questions say "R&D",
  and all three were wrong in split-companies. BM25 tokenizes "R&D" to tokens no row label
  contains, and the embeddings match it weakly. `msft-2024-table-01` ("How big was
  Microsoft's R&D bill?") found nothing and refused.
- **Options:** query rewriting with the LLM (a second model call per question, about 1 to 2
  seconds, and its own failure modes); adding "R&D" to the indexed text (a rebuild, and only
  helps BM25); a fixed table of abbreviations expanded in the query.
- **Choice:** the table: R&D, SG&A and PP&E, the abbreviations 10-K line items use, expanded
  before every retrieval stage (`spell_out_abbreviations`). Whole-word, case-insensitive,
  and "IPR&D" is left alone.
- **Evidence:** dev split, against split-companies. Hit@5 50% → 59%, MRR 0.41 → 0.46,
  evidence recall 52% → 56%, accuracy by hand 56% → 59% (tables 38% → 46%), false refusals
  31% → 25%. All three changes are R&D questions; no other row changed retrieval or grade.
  `msft-2024-table-01` is now right ($29,510 million). The two R&D comparisons now retrieve
  one company each, but are still wrong: Apple's R&D row is 2nd in its first stage and 7th
  after reranking; NVIDIA's is 28th, outside the 20 reranked, and the model gave NVIDIA's
  total operating expenses ($16,405 million) as its R&D. Both tagged ranking.
- **Trade-offs:** no measurable latency (p50 3.5 s → 3.6 s). It only knows the words listed;
  a general fix is query rewriting, left for later.

### Week 2 closed: where the pipeline stands (2026-12-12)
- **Path:** baseline 22% → structured parser 19% → sections 19% → hybrid 28% → rerank 50%
  → split-companies 56% → spell-out 59% (accuracy by hand, 32 answerable dev questions).
  Retrieval Hit@5 34% → 59%. Facts are 9 of 9; tables 6 of 13; comparisons 4 of 10.
- **What's wrong now:** 13 answers. 11 are ranking (evidence in the top 50, not the top 5),
  2 are paraphrases no search finds. No generation, parsing or label failures.
- **Not tried, on purpose:** chunk-size sweeps and a bigger answer model (qwen3:8b). The
  failure tags say the remaining errors are ranking, not chunking or reading, and the cheap
  ranking fixes are done. The next ones (reranking 50 candidates instead of 20, which found 1
  more question's evidence on retrieval alone; LLM query rewriting) each add seconds per
  question.
- **Decision:** stop tuning and ship (Week 3). The pipeline settings are frozen as in this run;
  the holdout gets scored once, on the deployed setup.

### Deployment: Streamlit Community Cloud, answers from Groq's free plan (2026-12-12)
- **Problem:** the deployed app can't reach this laptop's GPU, and nothing may cost money.
- **Options (free plans, as of December 2026; they change often):** Groq (about 1,000
  requests and 200,000 tokens a day per model, no card); OpenRouter's free models (50
  requests a day); Gemini's free tier (prompts may be used for training); Cerebras (a trial).
  Hosts: Streamlit Community Cloud (free, up to about 2.7 GB of memory, sleeps when idle);
  Hugging Face Spaces (reports that free CPU Spaces are now restricted).
- **Choice:** Groq with `openai/gpt-oss-20b`, which Groq lists for JSON-schema output in
  best-effort mode, through a small OpenAI-compatible client (`llm_provider = "openai"`).
  Streamlit, because the pipeline is already Python and the app is one file. The judge stays
  local (`judge_provider`), so hosted answers are graded the same way as local ones.
- **Rate limits and spend:** 50 questions a day across all visitors (a question uses about
  2,600 tokens, a comparison about 5,000), 10 an hour per visitor, 300-character questions.
  No card on the Groq account, so the spend cap is zero by construction.
- **Trade-offs:** the accuracy above was measured with qwen3.5:4b; the hosted model needs
  its own dev eval before any number about it is quoted. Groq's best-effort JSON sometimes
  fails validation, so the client retries it once or twice. The limits live in memory and
  reset on restart; Groq's own limits are the backstop. The app holds about 1 GB in memory.

### Answer model for the deployed app: gpt-oss-20b on Groq (2026-12-13)
- **Question:** the app can't use qwen3.5:4b, which runs on this laptop. Does a hosted model
  answer as well, and is the larger free one worth it?
- **Evidence:** dev split, spell-out pipeline unchanged (the same excerpts for every
  question), only the answer model swapped. Judge accuracy is 53% for all three.

  | Answer model | By hand | Correct refusals | False refusals | Wrong figure stated |
  |---|---|---|---|---|
  | qwen3.5:4b (local) | 59% | 89% | 25% | 3 |
  | gpt-oss-20b (Groq) | **59%** | **100%** | 38% | 1 |
  | gpt-oss-120b (Groq) | 56% | 100% | 28% | 3 |

  gpt-oss-20b fails exactly the same 13 questions as qwen3.5:4b; 11 are ranking failures and
  2 retrieval misses. gpt-oss-120b fails those 13 plus one: the right balance with no units
  ("$252,665 (as reported)"). Its refusals turn into partial answers that say the other
  company's figure isn't in the excerpts, which are still wrong.
  "Wrong figure stated" counts wrong answers that give a figure rather than refusing or
  saying it's missing: qwen3.5:4b's three are a payables change worked out from the
  cash-flow statement instead of the balance sheet, another year's goodwill, and NVIDIA's
  total operating expenses as its R&D.
- **Choice:** gpt-oss-20b. Same accuracy as the local model, refuses every unanswerable
  question, and where the local model guessed a figure, it mostly refuses instead. Groq gives each
  model its own free limits (1,000 requests a day, 8,000 tokens a minute), so 120b would cost
  nothing extra either; it just isn't better here.
- **What it says about the pipeline:** the answer model is not the bottleneck. Every remaining
  failure is evidence that never reaches the top 5, so the next gains are in ranking.
- **Judge:** 41 new hand labels (107 in all). The judge passed one wrong answer, the one with
  no units, its first false pass; its prompt checks that figures match, not that units are
  stated. It failed 3 right ones. Its number stays a rough lower bound, so the hand grades
  are the ones quoted.
- **Trade-offs:** latency in the app is 1.7 to 3.3 s per question, most of it the local
  search. Back to back, a comparison question (about 5,000 tokens) can hit the 8,000 tokens a
  minute limit; the client waits and retries, up to 30 s at a time.

### Holdout scored once: 88% by hand (2026-12-13)
- **What:** the 23 held-out questions, run once on the deployed setup (spell-out pipeline,
  gpt-oss-20b on Groq), after tuning stopped. Nothing was changed after seeing the result.
- **Result:** 15 of 17 answerable right by hand (facts 7 of 7, tables 5 of 6, comparisons 3
  of 4); all 6 unanswerable refused; false refusals 12%; Hit@5 71%, MRR 0.51. The judge
  gives 59%: it failed 5 right answers (three figures rounded to billions as the filing's own
  Item 7 text rounds them, one with extra true detail, one giving the gap without both totals)
  and passed no wrong one.
- **The two failures:** both refusals, both ranking. aapl-2025-table-02: the cash-flow PP&E
  row at fused rank 30, outside the 20 reranked. msft-2025-comparison-01: the two headcount
  sentences at BM25 ranks 32 and 33, but dense ranks 64 and 180, so fusion drops them below
  the 20 reranked.
- **Reading it:** higher than dev's 59%, so no sign that tuning on dev overfit. With 17
  questions the 95% interval is 66% to 97%, and the gap to dev could be chance (Fisher's
  exact test, p = 0.05). The held-out questions also suit retrieval better: three table
  answers come from an Item 7 sentence giving the figure in billions, while four of the seven
  dev table failures are balance-sheet rows with no such sentence. The evidence lists only
  name the table figures, so Hit@5 counts those three as misses; the labels stay as written,
  since changing them after scoring would be tuning on the holdout.
- **Overall:** 34 of 49 answerable questions (69%), dev and holdout together. 13 of the 15
  failures are ranking, so ranking is still where the next gains are.
- **Judge:** 15 new hand labels (122 in all).

### Graph neighbors in the rerank pool, the GraphRAG Zero idea: not adopted (2026-12-14)
- **Question:** Microsoft's GraphRAG Zero builds its graph from embedding similarity, with no
  LLM calls at index time. 13 of the 15 wrong answers (dev and holdout) are ranking failures.
  Would giving evidence a second way in, as the neighbor of a chunk the search found, fix some?
- **Test:** retrieval alone, dev split, 32 answerable questions, no answer model (the holdout
  is spent). Before reranking, add the neighbors of each of the 20 candidates, then rerank and
  keep 5 as now (5 per company for comparisons), so the excerpts and tokens don't grow.

  | Candidates reranked | Hit@5 | All evidence found | Evidence recall | Search p50 |
  |---|---|---|---|---|
  | 20 (current) | 59% | 16 of 32 | 56% | 1.3 s |
  | 20 + the chunk before and after each, same filing and Item | 59% | 17 | 58% | 3.7 s |
  | 20 + each one's 2 most similar chunks by embedding, same filing | 62% | 17 | 59% | 3.4 s |
  | 50, no neighbors (control: just a bigger pool) | 66% | 18 | 61% | 3.6 s |

- **Why it doesn't pay:** the graph does find new evidence. For msft-2025-table-02 (the
  balance-sheet row whose chunk lost its title) and amzn-2024-table-01, the neighbors brought
  in a chunk that neither top-50 list had. Both times the reranker then left it out of the top
  5: an untitled table row doesn't look relevant to it. The same happens to evidence already
  in the pool: of the 16 questions without all their evidence, 6 had all of it among the
  candidates with neighbors added (7 with 50 candidates), but not in the top 5. The
  bottleneck is the reranker's choice, not the pool.
- **Decision:** keep the pipeline as it is. Neither graph variant beats a bigger pool, and all
  three roughly triple the search time. No answer-model eval was run, since on retrieval alone
  each graph variant gained at most one question.
- **What it points to:** give each chunk its table or section title (in the text the reranker
  reads), so a split table's later rows still say what they are.

### Tool-using agent: SQL over the filings' XBRL figures for numbers, RAG for text (2026-12-18)
- **Problem:** tables (46% by hand on dev) and comparisons (40%) were the weak spots, and every
  one of the 13 misses had its figure in a table the reranker didn't put in the top 5. The
  answer model also did the arithmetic, with nothing checking it.
- **Options:** keep tuning ranking (a bigger pool, table titles in chunks); EDGAR's
  companyfacts API; or parse the inline XBRL in the filings already downloaded.
- **Choice:** parse the inline XBRL (`xbrl.py`). companyfacts drops dimensional facts, so it
  has no AWS, Google Cloud or NVIDIA Data Center revenue; the filings' own tags do. Each fact
  keeps its period, segment members and the row label from its table, and is mapped to a
  fiscal year by counting back from the filing's report date. A figure reported in several
  filings keeps its first report. The result is a SQLite view, `financials`, in USD millions.
  An agent (`agent.py`) gets four tools: `find_metrics` (search the metric names), `run_sql`,
  `search_filings` (the RAG pipeline, unchanged) and `answer`. The first tool call is the
  routing decision, so there is no separate router call. A refusal, or more than 6 turns, on
  the SQL side falls back to RAG.
- **Arithmetic in code:** every figure in a SQL-based answer must appear in a query result, in
  dollars, thousands, millions or billions, or times 100 for a percentage. If not, the answer
  goes back once with "compute it in SQL", and a second miss is accepted but flagged.
- **SQL guard:** read-only connection, an authorizer that allows only SELECT and reads, one
  statement, a 2-second limit and 30 rows.
- **Evidence (dev, 32 answerable, by hand):**

  | | RAG, qwen3.5:4b | Agent, qwen3.5:4b | RAG, gpt-oss-20b | Agent, gpt-oss-20b |
  |---|---|---|---|---|
  | All | 59% | 88% | 59% | 100% |
  | Table (13) | 46% | 92% | 46% | 100% |
  | Comparison (10) | 40% | 80% | 40% | 100% |
  | Fact (9) | 100% | 89% | 100% | 100% |
  | False refusals | 25% | 0% | 38% | 0% |

  Runs 20261212-233056, 20261218-033605, 20261213-003836 and 20261218-035515. Correct refusals
  are unchanged (89% and 100%).
- **What the check caught:** 8 answers sent back for a difference worked out in the model's
  head. One was wrong (qwen3.5:4b: $2,078 million instead of $2,062 million); the rest were
  right and got recomputed in SQL anyway.
- **What it doesn't catch:** qwen3.5:4b's 4 misses all passed it. It selected R&D for two
  companies without the ticker column and swapped them, read the FY2022 row as FY2024, used
  `ORDER BY fiscal_year DESC LIMIT 1` for a 2024 question, and counted "All Other" as a
  Google segment. The check proves a figure came from a query, not that the query or its
  reading was right. A rule to always select ticker and fiscal_year would likely fix two of
  these; not added, so both agent runs use the same code.
- **Caveats:** the dev set was used while building: I checked that the facts database holds
  its 20 table and comparison figures, and tried three of its questions with qwen3.5:4b while
  fixing units (values in millions) and loops (a repeated identical call is refused). 32 of 32
  has a 95% interval of 89% to 100%. The holdout hasn't been scored with the agent.
- **Trade-offs:** about 2.4 model calls a question instead of 1 and 1.5 times the input
  tokens; the dev run used about 99 of Groq's 100 free requests a day, so the web app (50
  questions a day) can't switch to it on the free plan as is. The facts database (4.9 MB) and
  its metric-name vectors (4.6 MB) live in `data/facts`, built by `filings-rag build-facts`.
- **Judge:** 48 new hand labels (170 in all). It agreed on every Groq answer and failed two
  right qwen3.5:4b answers for extra detail.

### Holdout scored once with the agent (2026-12-19)

- **Result:** 15 of 17 answerable by hand (88%), 5 of 6 unanswerable refused, false refusals
  6% (1 of 17). The judge (qwen3:8b) gave 82%; it failed one right answer for extra detail.
  Run 20261219-220630_holdout-agent, gpt-oss-20b on Groq, one row retried after a 429.
- **By type, against the RAG holdout (20261213-222801, same model):**

  | | RAG | Agent |
  |---|---|---|
  | All (17) | 88% | 88% |
  | Table (6) | 83% | 100% |
  | Comparison (4) | 75% | 75% |
  | Fact (7) | 100% | 86% |
  | Correct refusals (6) | 100% | 83% |
  | False refusals | 12% | 6% |

- **Routes:** 12 to SQL, 6 to text search, 5 SQL-to-RAG fallbacks. The figure check sent back
  2 answers, both differences worked out in the model's head and both right after recomputing.
- **What each miss did:**
  - Activision price: it queried `DebtInstrumentFaceAmount` for Activision and answered
    $3,600 million (debt Microsoft assumed) instead of $75.4 billion. RAG had this right.
  - R&D headcount (81,000 to 80,000): routed to text search, which didn't find it and refused.
    RAG refused this one too.
  - "What did NVIDIA pay to acquire AMD?" (unanswerable): it found
    `PaymentsToAcquireBusinessesNetOfCashAcquired` ($1,007 million) and called it the price of
    AMD. The figure check passed it, since the number is in a query result.
- **How far to trust it:** 15 of 17 has a 95% interval (Clopper-Pearson) of 64% to 99%, so
  the agent and RAG can't be told apart on the holdout. The agent's dev-set edge on tables and
  comparisons shows up as one extra table answer; both misses on the SQL side were a real tag
  read as the wrong thing, which the check can't catch.
- **Not changed:** no code or prompt changes from these results. A rule to refuse when the
  query result doesn't name the entity asked about would likely catch the AMD answer; not
  added, since it would be tuned on the holdout.
