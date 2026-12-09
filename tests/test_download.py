import json

from filings_rag.ingest.download import load_filings, select_10k_filings

KEYS = ("form", "reportDate", "filingDate", "accessionNumber", "primaryDocument")
FILINGS = [  # newest first, as EDGAR lists them (values are made up)
    ("10-Q", "2025-07-27", "2025-08-27", "0000000000-25-000006", "q2.htm"),
    ("10-K/A", "2025-01-26", "2025-03-10", "0000000000-25-000005", "amend.htm"),
    ("10-K", "2025-01-26", "2025-02-26", "0000000000-25-000004", "fy25.htm"),
    ("10-K", "2024-01-28", "2024-02-21", "0000000000-24-000003", "fy24.htm"),
    ("10-K", "2023-01-29", "2023-02-24", "0000000000-23-000002", "fy23.htm"),
    ("8-K", "", "2023-01-05", "0000000000-23-000001", "8k.htm"),
]


def submissions(rows):
    """Shaped like data.sec.gov/submissions/CIK##########.json: parallel lists per field."""
    return {"filings": {"recent": {key: [r[i] for r in rows] for i, key in enumerate(KEYS)}}}


SUBMISSIONS = submissions(FILINGS)


def test_picks_original_10ks_for_requested_years():
    picked = select_10k_filings(SUBMISSIONS, "NVDA", 1045810, [2024, 2025])
    assert [f["fiscal_year"] for f in picked] == [2024, 2025]
    fy25 = picked[1]
    assert fy25["form"] == "10-K"
    assert fy25["filing_date"] == "2025-02-26"  # the original, not the 10-K/A amendment
    assert fy25["url"] == (
        "https://www.sec.gov/Archives/edgar/data/1045810/000000000025000004/fy25.htm"
    )


def test_keeps_the_newest_filing_when_a_year_repeats():
    refiled = ("10-K", "2025-01-26", "2025-04-01", "0000000000-25-000099", "fy25-v2.htm")
    [fy25] = select_10k_filings(submissions([refiled, *FILINGS]), "NVDA", 1045810, [2025])
    assert fy25["accession"] == "0000000000-25-000099"


def test_missing_years_are_simply_absent():
    assert select_10k_filings(SUBMISSIONS, "NVDA", 1045810, [2019]) == []


def test_load_filings_reads_saved_metadata(tmp_path):
    [meta] = select_10k_filings(SUBMISSIONS, "NVDA", 1045810, [2025])
    folder = tmp_path / "NVDA"
    folder.mkdir()
    (folder / "2025_10-K.json").write_text(json.dumps(meta), encoding="utf-8")
    assert load_filings(tmp_path) == []  # metadata without the HTML is ignored

    (folder / "2025_10-K.htm").write_text("<html></html>", encoding="utf-8")
    [filing] = load_filings(tmp_path)
    assert (filing.ticker, filing.fiscal_year, filing.path.name) == ("NVDA", 2025, "2025_10-K.htm")
