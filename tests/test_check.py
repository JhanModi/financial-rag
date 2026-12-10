import pytest

from filings_rag.evaluation.check import (
    TOO_COMMON,
    check_questions,
    find_in_chunks,
    summarize_questions,
)
from filings_rag.evaluation.metrics import normalize
from filings_rag.schema import Chunk, EvalQuestion, Evidence

# The same filing as each parser renders it: only the structured one labels table cells.
STRUCTURED = (
    "Research and development | 2024: $31,370 | 2023: $29,915\n"
    "As of September 28, 2024, we had approximately 164,000 full-time equivalent employees."
)
BASIC = (
    "Research and development | $ | 31,370 | $ | 29,915\n"
    "As of September 28, 2024, we had approximately 164,000 full-time equivalent employees."
)
TEXTS = {
    ("basic", "AAPL", 2024): normalize(BASIC),
    ("structured", "AAPL", 2024): normalize(STRUCTURED),
}
CHUNKS = [
    Chunk(
        "AAPL_2024_00001",
        "AAPL",
        2024,
        "Research and development | 2024: $31,370 | 2023: $29,915",
        "Item 7",
    ),
    Chunk(
        "AAPL_2024_00002",
        "AAPL",
        2024,
        "As of September 28, 2024, we had approximately 164,000",
        "Item 1",
    ),
    Chunk("AAPL_2024_00003", "AAPL", 2024, "full-time equivalent employees.", "Item 1"),
]


def question(quote=None, section=None, year=2024, qid="aapl-2024-table-01"):
    evidence = [Evidence("AAPL", year, section=section, quote=quote)]
    return EvalQuestion(qid, "How much did Apple spend on R&D?", "table", "$31,370M", evidence)


def check(q, chunks=CHUNKS):
    return [(f.level, f.message) for f in check_questions([q], TEXTS, chunks)]


def test_a_good_quote_has_no_findings():
    assert check(question("31,370", section="Item 7")) == []


def test_a_quote_missing_from_the_filing_is_an_error():
    [(level, message)] = check(question("31,730"))  # digits swapped
    assert level == "error" and "isn't in the AAPL FY2024 filing" in message


def test_table_formatting_only_matches_the_structured_parser():
    [(level, message)] = check(question("Research and development | 2024: $31,370"))
    assert level == "warning" and "only in the structured parser's text" in message


def test_a_quote_across_a_chunk_boundary_is_an_error():
    [(level, message)] = check(question("approximately 164,000 full-time equivalent employees"))
    assert level == "error" and "crosses a chunk boundary" in message


def test_a_common_quote_is_a_warning():
    common = [
        Chunk(f"AAPL_2024_{i:05d}", "AAPL", 2024, "Research and development")
        for i in range(TOO_COMMON + 1)
    ]
    [(level, message)] = check(question("research and development"), chunks=common)
    assert level == "warning" and f"{TOO_COMMON + 1} AAPL chunks" in message


def test_the_wrong_section_is_a_warning():
    [(level, message)] = check(question("31,370", section="Item 8"))
    assert level == "warning" and "is in Item 7" in message and "not Item 8" in message


def test_a_filing_that_was_never_downloaded_is_an_error():
    [(level, message)] = check(question("31,370", year=2023))
    assert level == "error" and "no AAPL FY2023 filing" in message


def test_section_only_evidence_is_not_looked_up():
    assert check(question(quote=None, section="Item 7")) == []


def test_find_matches_like_the_eval_and_shows_context():
    [match] = find_in_chunks("  RESEARCH and\ndevelopment ", CHUNKS, width=5)
    assert match.chunk.id == "AAPL_2024_00001"
    assert match.snippet == "Research and development | 20..."


def test_find_filters_by_company_and_year():
    assert len(find_in_chunks("2024", CHUNKS)) == 2
    assert find_in_chunks("2024", CHUNKS, ticker="msft") == []
    assert find_in_chunks("2024", CHUNKS, ticker="aapl", year=2025) == []
    with pytest.raises(ValueError):
        find_in_chunks("   ", CHUNKS)


def test_the_summary_counts_types_companies_years_and_splits():
    questions = [
        question("31,370", qid="a"),
        EvalQuestion("b", "Tesla revenue?", "unanswerable", None, []),
    ]
    types, companies, years, splits = summarize_questions(questions, holdout_fraction=0.3)
    assert types == "types:      table 1 | unanswerable 1"
    assert companies == "companies:  AAPL 1"
    assert years == "years:      2024 1"
    assert splits.startswith("splits:") and sum(int(w) for w in splits.split() if w.isdigit()) == 2
