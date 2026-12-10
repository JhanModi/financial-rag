import pytest

from filings_rag.evaluation.metrics import (
    evidence_recall,
    first_relevant_rank,
    hit_rate,
    is_relevant,
    mean,
    mrr,
    normalize,
    percentile,
)
from filings_rag.schema import Chunk, Evidence


def chunk(text, ticker="NVDA", year=2025, section=None, cid="c"):
    return Chunk(id=cid, ticker=ticker, fiscal_year=year, text=text, section=section)


def test_normalize_flattens_sec_typography():
    raw = "Data\u00a0Center\u2019s  \u201cRevenue\u201d \u2014 Up"  # nbsp, curly quotes, em dash
    assert normalize(raw) == 'data center\'s "revenue" - up'


def test_quote_matches_despite_typography_and_whitespace():
    c = chunk("Our Data\u00a0Center   revenue grew\nstrongly.")
    assert is_relevant(c, Evidence("NVDA", 2025, quote="data center revenue grew"))


def test_a_quote_never_matches_another_company():
    c = chunk("Data Center revenue grew")
    assert not is_relevant(c, Evidence("AAPL", 2025, quote="Data Center revenue"))


def test_a_quote_matches_in_any_of_the_companys_filings():
    # The FY2025 10-K repeats FY2024's figures, so it answers a FY2024 question too.
    later_filing = chunk("Research and development | 2025: $34,550 | 2024: $31,370", year=2025)
    assert is_relevant(later_filing, Evidence("NVDA", 2024, quote="31,370"))


def test_section_evidence_needs_sectioned_chunks_from_that_year():
    ev = Evidence("NVDA", 2025, section="Item 1A")
    assert not is_relevant(chunk("anything"), ev)
    assert is_relevant(chunk("anything", section="item 1a"), ev)
    assert not is_relevant(chunk("anything", section="Item 1A", year=2024), ev)


def test_first_relevant_rank_is_one_based():
    chunks = [chunk("noise"), chunk("more noise"), chunk("the answer is here")]
    ev = [Evidence("NVDA", 2025, quote="answer is here")]
    assert first_relevant_rank(chunks, ev) == 3
    assert first_relevant_rank(chunks[:2], ev) is None


def test_evidence_recall_counts_each_evidence_item():
    chunks = [chunk("Microsoft R&D was X", ticker="MSFT")]
    ev = [Evidence("MSFT", 2025, quote="R&D was X"), Evidence("GOOGL", 2025, quote="R&D was Y")]
    assert evidence_recall(chunks, ev) == 0.5


def test_evidence_recall_rejects_empty_evidence():
    with pytest.raises(ValueError):
        evidence_recall([chunk("x")], [])


def test_hit_rate_and_mrr():
    ranks = [1, 2, None, 4]
    assert hit_rate(ranks, k=3) == 0.5
    assert mrr(ranks) == pytest.approx((1 + 0.5 + 0 + 0.25) / 4)
    assert hit_rate([], k=5) is None
    assert mrr([]) is None


def test_mean_and_percentile():
    assert mean([]) is None
    assert mean([True, False, True, True]) == 0.75
    values = [100, 200, 300, 400, 1000]
    assert percentile(values, 50) == 300
    assert percentile(values, 95) == 1000
    assert percentile([], 50) is None
