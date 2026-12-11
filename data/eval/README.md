# Eval set

`questions.jsonl` is the real eval set: one JSON object per line, written by you.
`questions.example.jsonl` shows the format with placeholders.
`judge_labels.jsonl` holds hand grades of real answers, used to check the answer judge (see the
end of this file).

## Workflow

1. Read a filing as the pipeline sees it, in `data/processed/<TICKER>/<year>.txt`, and pick a fact.
2. Find an exact quote next to the answer:
   ```powershell
   uv run filings-rag find "1,556,000" --ticker AMZN
   ```
3. Add one line to `questions.jsonl`.
4. Check the whole file (about 20 seconds). Fix every error, and read every warning:
   ```powershell
   uv run filings-rag check-eval
   ```

## Fields

| Field | Meaning |
|---|---|
| `id` | `<tickers>-<year>-<type>-<nn>`, e.g. `aapl-2024-table-01`. Its hash decides dev vs. holdout (about 30% held out), so never rename one. |
| `type` | `fact`, `table`, `comparison` or `unanswerable` |
| `question` | In a user's words, not the filing's (see below). |
| `answer` | Reference answer, with units. `null` for unanswerable questions. |
| `evidence` | Where the answer lives: `ticker`, `fiscal_year` (the filing you copied from), `section`, `quote`. Empty for unanswerable questions. |
| `notes` | Optional. |

## Quotes

Retrieval counts as a hit when a retrieved chunk contains the quote, so the eval set keeps
working however you chunk the filings.

- **Table figures: quote the number alone, as printed:** `31,370`, not
  `Research and development | 2024: $31,370`. The ` | ` and `2024:` labels come from the
  structured parser, and the baseline runs on the basic parser, which never matches them.
- **Prose: 5 to 15 words from one sentence.** A quote that crosses a chunk boundary matches
  nothing, so shorter is safer.
- **Distinctive.** `check-eval` warns when a quote is in more than 10 of a company's chunks.
- **Any of the company's filings counts.** Each 10-K repeats prior years' figures, so a FY2025
  chunk showing `2024: $31,370` answers a FY2024 question too.
- **Sections** are "Item 1A", "Item 7" and so on, or "Cover" for everything before Item 1.
  NVIDIA's financial statements are under Item 15; its Item 8 only points to them.

## Question types

Aim for about 15 of each, spread across all five companies and both years.

| Type | What it tests | Example |
|---|---|---|
| `fact` | A fact stated in prose | How many people did Amazon employ at the end of 2024? |
| `table` | A figure that's only in a table | What did Apple spend on R&D in fiscal 2024? |
| `comparison` | Two companies or two years, with one evidence item per figure | Which spent more on R&D in 2025, Microsoft or Alphabet? |
| `unanswerable` | Refusing when the filings don't say | What was Tesla's revenue in 2024? |

The best unanswerable questions look answerable:
- **A company outside the set:** Tesla, Meta.
- **Years the filings don't cover:** the 10-Ks have figures for fiscal 2022 to 2025, so ask about fiscal 2020.
- **Forecasts:** for example, revenue in 2030.
- **Details 10-Ks don't disclose:** Apple doesn't report iPhone unit sales.

## Writing good questions

- **Use a user's words.** Ask "How many people work at Amazon?", not "full-time and part-time
  employees". Copying the filing's wording makes retrieval look better than it is.
- **Read the filings.** Don't ask an LLM for questions: it tends to write ones that are easy
  to retrieve.
- **Include hard ones:** figures that only appear in tables, questions where the year
  matters, and comparisons across companies. Those are what Week 2's experiments will fix.

## Judge labels

`filings-rag eval` grades answers with an LLM judge (`evaluation/judge.py`). A judge is a
measurement, so `uv run filings-rag check-judge` grades every answer in `judge_labels.jsonl`
and reports how often it agrees with the hand grade, and which way it's wrong when it isn't.
Passing a wrong answer is the worse mistake: it inflates accuracy.

Each line is one answer a run produced: `id`, `question`, `reference`, `answer`, `correct`
(your grade), `note` (why, when it isn't obvious) and `runs`. Grade strictly: every figure
must match the reference, for the right company and year; an answer that says the
information isn't there is wrong. Add labels when a new kind of answer shows up, and re-run
`check-judge` after changing the judge's model or prompt.

`eval` and `grade` copy these grades into the run file as `hand_correct`, next to the judge's
`correct` (a refusal is wrong by hand too), report accuracy by hand when answers are labelled,
and print every answer where the two disagree.
