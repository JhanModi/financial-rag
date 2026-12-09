# Eval set

`questions.jsonl` is the real eval set: one JSON object per line. `questions.example.jsonl` shows
the format with placeholders. Don't copy it into the real file without replacing them.

| Field | Meaning |
|---|---|
| `id` | Unique and stable. Its hash decides dev vs. holdout, so never rename it. |
| `type` | `fact`, `table`, `comparison` or `unanswerable` |
| `question` | Phrase it the way a real user would, not by copying the filing's wording. |
| `answer` | Reference answer, with units. `null` for unanswerable questions. |
| `evidence` | Where the answer lives: `ticker`, `fiscal_year`, and a `quote` and/or `section`. |
| `notes` | Optional. |

**Use a `quote` for evidence.** Pick a short phrase (5 to 15 words) copied verbatim from the
filing's text, next to the answer. Retrieval counts as a hit when a retrieved chunk contains that
phrase. That stays true however you chunk the documents, so the eval set survives your
experiments. Keep quotes short: one that crosses a chunk boundary won't match any chunk.

**Sections** are named "Item 1A", "Item 7" and so on, or "Cover" for everything before Item 1.
Use the section the text actually sits in: NVIDIA's financial statements are under Item 15, and
its Item 8 only points to them.

**Comparison questions** get one evidence item per company and year. Evidence recall tells you
whether retrieval found all of them, not just one.

**Aim for** about 60 questions to start: roughly 15 of each type. Write them by reading the
filings, not by asking an LLM, which tends to produce questions that are easy to retrieve.
About 30% are held out automatically (see `evaluation/dataset.py`).
