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
- **Choice:** 1500 characters with 200 of overlap. The estimate should be confirmed with the
  real tokenizer once the indexer is built.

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

### Answers: Claude with structured outputs
- **Choice:** a JSON schema guarantees the answer, citation numbers and refusal flag come back
  parseable, so refusals don't depend on matching phrases like "I couldn't find".
