from itertools import pairwise
from pathlib import Path

import pytest

from filings_rag.chunking import chunk_filing, fixed_windows, pack_sentences
from filings_rag.evaluation.metrics import normalize
from filings_rag.schema import Filing

FILING = Filing(
    ticker="NVDA",
    fiscal_year=2025,
    form="10-K",
    cik=1045810,
    accession="0001045810-25-000023",
    filing_date="2025-02-26",
    report_date="2025-01-26",
    url="https://www.sec.gov/example",
    path=Path("nvda.htm"),
)

SENTENCES = [f"Sentence number {i} talks about data center revenue." for i in range(40)]
PROSE = " ".join(SENTENCES[:20]) + "\n" + " ".join(SENTENCES[20:])  # two long paragraphs
ROW = "Product | 2025: $63,946 | 2024: $64,773 | 2023: $64,699"


# --- fixed -------------------------------------------------------------------------------------


def test_fixed_windows_cover_the_text_with_overlap():
    text = "abcdefghij" * 50
    windows = fixed_windows(text, size=120, overlap=20)
    assert all(len(window) <= 120 for window in windows)
    assert all(a[-20:] == b[:20] for a, b in pairwise(windows))  # neighbours share 20
    assert windows[0] + "".join(window[20:] for window in windows[1:]) == text


def test_fixed_windows_of_empty_text():
    assert fixed_windows("", 100, 10) == []


# --- sentences ---------------------------------------------------------------------------------


def test_chunks_respect_the_size_limit():
    assert all(len(chunk) <= 300 for chunk in pack_sentences(PROSE, size=300, overlap=60))


def test_sentences_and_table_rows_are_never_cut():
    text = PROSE + "\n" + "\n".join([ROW] * 10)
    chunks = pack_sentences(text, size=300, overlap=60)
    for piece in [*SENTENCES, ROW]:
        assert any(piece in chunk for chunk in chunks), piece


def test_each_chunk_starts_by_repeating_the_end_of_the_previous_one():
    chunks = pack_sentences(PROSE, size=300, overlap=60)
    assert len(chunks) > 3
    for previous, chunk in pairwise(chunks):
        shared = next(n for n in range(len(chunk), 0, -1) if previous.endswith(chunk[:n]))
        assert shared >= 60  # at least `overlap` characters, in whole sentences
        assert chunk[:shared].endswith(".")


def test_a_short_quote_across_a_chunk_boundary_stays_whole_in_one_chunk():
    chunks = pack_sentences(PROSE, size=300, overlap=60)
    boundary_end = chunks[0].split(". ")[-1]  # the last sentence of the first chunk
    next_start = chunks[1][len(chunks[1].split(". ")[0]) + 2 :].split(". ")[0]
    quote = f"{boundary_end[-25:]} {next_start[:25]}"
    assert any(normalize(quote) in normalize(chunk) for chunk in chunks)


def test_a_sentence_longer_than_a_chunk_is_cut_between_words():
    text = "word " * 200  # 1,000 characters with no sentence break
    chunks = pack_sentences(text.strip(), size=300, overlap=0)
    assert all(len(chunk) <= 300 for chunk in chunks)
    assert " ".join(chunks).split() == text.split()


def test_without_overlap_no_text_is_repeated():
    chunks = pack_sentences(PROSE, size=300, overlap=0)
    assert normalize(" ".join(chunks)) == normalize(PROSE)


# --- chunk_filing ------------------------------------------------------------------------------

FILING_TEXT = "\n".join(
    [
        "UNITED STATES SECURITIES AND EXCHANGE COMMISSION",
        "Item 1. Business",
        *SENTENCES[:10],
        "Item 1A. Risk Factors",
        *SENTENCES[10:20],
    ]
)


@pytest.mark.parametrize("strategy", ["fixed", "sentences", "sections"])
def test_chunks_carry_ids_and_filing_metadata(strategy):
    chunks = chunk_filing(FILING, FILING_TEXT, size=300, overlap=60, strategy=strategy)
    assert chunks[0].id == "NVDA_2025_00000"
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    assert all(chunk.ticker == "NVDA" and chunk.fiscal_year == 2025 for chunk in chunks)


def test_section_chunks_never_cross_an_item_and_are_labelled():
    chunks = chunk_filing(FILING, FILING_TEXT, size=300, overlap=60, strategy="sections")
    assert {chunk.section for chunk in chunks} == {"Cover", "Item 1", "Item 1A"}
    for chunk in chunks:
        if chunk.section == "Item 1":
            assert "Risk Factors" not in chunk.text


def test_only_section_chunks_carry_a_section():
    for strategy in ("fixed", "sentences"):
        chunks = chunk_filing(FILING, FILING_TEXT, size=300, overlap=60, strategy=strategy)
        assert all(chunk.section is None for chunk in chunks)


def test_bad_settings_are_errors():
    with pytest.raises(ValueError, match="overlap"):
        chunk_filing(FILING, FILING_TEXT, size=100, overlap=100, strategy="fixed")
    with pytest.raises(ValueError, match="fixed, sentences, sections"):
        chunk_filing(FILING, FILING_TEXT, size=300, overlap=60, strategy="semantic")
