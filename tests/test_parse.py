import pytest

from filings_rag.config import get_settings
from filings_rag.ingest.parse import (
    COVER,
    get_parser,
    html_to_text,
    html_to_text_basic,
    split_sections,
)

BOTH_PARSERS = pytest.mark.parametrize("to_text", [html_to_text, html_to_text_basic])

HTML = """<html><head><title>nvda-20250126</title><style>.x { color: red }</style></head>
<body>
<div style="display: none"><ix:header><ix:hidden>hidden-xbrl-fact</ix:hidden></ix:header></div>
<script>var tracking = 1;</script>
<p><span>Data Center</span><span> revenue&nbsp;grew</span> 142%.</p>
<p>Item 1A. Risk Factors</p>
<table>
  <tr><td>Revenue</td><td></td><td>$</td><td>130,497</td><td></td></tr>
  <tr><td></td><td></td></tr>
</table>
</body></html>"""


def lines_of(to_text, html: str) -> list[str]:
    return to_text(f"<html><body>{html}</body></html>").splitlines()


# --- both parsers ------------------------------------------------------------------------------


@BOTH_PARSERS
def test_drops_hidden_and_non_prose_content(to_text):
    text = to_text(HTML)
    for unwanted in ("hidden-xbrl-fact", "tracking", "color: red", "nvda-20250126"):
        assert unwanted not in text


@BOTH_PARSERS
def test_keeps_paragraphs_on_their_own_lines(to_text):
    lines = to_text(HTML).splitlines()
    assert "Data Center revenue grew 142%." in lines
    assert "Item 1A. Risk Factors" in lines
    assert all(line.strip(" |") for line in lines)  # no lines made only of empty cells


@BOTH_PARSERS
def test_accepts_bytes(to_text):
    assert "Item 1A. Risk Factors" in to_text(HTML.encode("utf-8"))


def test_basic_parser_joins_cells_with_pipes():
    assert "Revenue | $ | 130,497" in html_to_text_basic(HTML).splitlines()


# --- tables ------------------------------------------------------------------------------------

# Shaped like Microsoft's income statement: every cell wraps its text in a <p>, "$" and ")"
# sit in cells of their own, and headings use colspan.
INCOME_STATEMENT = """<table>
<tr><td><p>(In millions, except per share amounts)</p></td></tr>
<tr><td><p>Year Ended June 30,</p></td><td></td><td colspan="2"><p>2025</p></td><td></td>
    <td colspan="2"><p>2024</p></td></tr>
<tr><td><p>Revenue:</p></td></tr>
<tr><td><p>Product</p></td><td></td><td><p>$</p></td><td><p>63,946</p></td><td></td>
    <td><p>$</p></td><td><p>64,773</p></td></tr>
<tr><td><p>Other income (expense), net</p></td><td></td><td></td><td><p>(4,901</p></td>
    <td><p>)</p></td><td></td><td><p>(1,646</p></td><td><p>)</p></td></tr>
</table>"""

# Shaped like Apple's net sales table: "%" in its own cell, numbers spanning two columns.
NET_SALES = """<table>
<tr><td colspan="3"></td><td colspan="3">2024</td><td colspan="3">Change</td>
    <td colspan="3">2023</td></tr>
<tr><td colspan="3">Americas</td><td>$</td><td>167,045</td><td></td><td colspan="2">3</td>
    <td>%</td><td>$</td><td>162,560</td><td></td></tr>
<tr><td colspan="3">Greater China</td><td colspan="2">66,952</td><td></td>
    <td colspan="2">(8)</td><td>%</td><td colspan="2">72,559</td><td></td></tr>
</table>"""


def test_table_rows_stay_on_one_line_with_numbers_labelled_by_column():
    assert lines_of(html_to_text, INCOME_STATEMENT) == [
        "(In millions, except per share amounts)",
        "Year Ended June 30, | 2025 | 2024",
        "Revenue:",
        "Product | 2025: $63,946 | 2024: $64,773",
        "Other income (expense), net | 2025: (4,901) | 2024: (1,646)",
    ]


def test_basic_parser_breaks_such_tables_into_one_cell_per_line():
    # The problem the structured parser fixes: Microsoft's numbers ended up alone on a line.
    assert "63,946" in lines_of(html_to_text_basic, INCOME_STATEMENT)


def test_percent_and_dollar_cells_merge_into_their_numbers():
    lines = lines_of(html_to_text, NET_SALES)
    assert "Americas | 2024: $167,045 | Change: 3% | 2023: $162,560" in lines
    assert "Greater China | 2024: 66,952 | Change: (8)% | 2023: 72,559" in lines


def test_tables_without_numbers_stay_plain_rows():
    html = "<table><tr><td>Name</td><td>Position</td></tr><tr><td>Ada</td><td>CEO</td></tr></table>"
    assert lines_of(html_to_text, html) == ["Name | Position", "Ada | CEO"]


# --- page furniture ----------------------------------------------------------------------------


def paged(*bodies: str) -> str:
    """A filing whose pages carry a running header and footer, like the real ones."""
    pages = [
        '<div><a href="#toc">Table of Contents</a></div><div>PART I</div><div>Item 1A</div>'
        f"{body}"
        f"<table><tr><td>Acme Corp.</td><td>2024 Form 10-K</td><td>{number}</td></tr></table>"
        f"<div>{number}</div>"
        for number, body in enumerate(bodies, start=1)
    ]
    return '<hr style="page-break-after:always"/>'.join(pages)


PAGES = paged(
    "<p>Item 1A. Risk Factors</p><p>Our business depends on</p>",
    "<p>demand for our products.</p><p>(In millions)</p><p>Competition is intense.</p>",
    "<p>(In millions)</p><p>Supply chains can fail.</p>",
    "<p>Regulation keeps changing.</p>",
)


def test_page_headers_footers_and_numbers_are_removed():
    assert lines_of(html_to_text, PAGES) == [
        "Item 1A. Risk Factors",  # a real heading, unlike the bare "Item 1A" page header
        "Our business depends on demand for our products.",  # rejoined across the page break
        "(In millions)",  # units are never treated as page furniture
        "Competition is intense.",
        "(In millions)",
        "Supply chains can fail.",
        "Regulation keeps changing.",
    ]


def test_basic_parser_keeps_page_furniture():
    lines = lines_of(html_to_text_basic, PAGES)
    assert lines.count("Table of Contents") == 4
    assert "Acme Corp. | 2024 Form 10-K | 3" in lines


# --- sections ----------------------------------------------------------------------------------

FILING = [
    "UNITED STATES SECURITIES AND EXCHANGE COMMISSION",
    "TABLE OF CONTENTS",
    "Item 1. | Business | Page: 1",
    "Item 1A. | Risk Factors | Page: 5",
    "Item 7. | Management's Discussion and Analysis | Page: 20",
    "PART I",
    "Item 1. Business",
    "We design chips.",
    "We sell them worldwide.",
    "Item 1A. Risk Factors",
    "Demand may fall.",
    "Item 1 of this report describes our products.",  # a cross-reference, not a heading
    "ITEM 7.MANAGEMENT'S DISCUSSION AND ANALYSIS",  # no space after the period
    "Revenue grew.",
    "Item 8",  # title on the next line
    "Financial Statements and Supplementary Data",
    "Revenue | 2025: $100",
]


def test_split_sections_skips_the_table_of_contents():
    sections = split_sections("\n".join(FILING))
    assert [label for label, _ in sections] == [COVER, "Item 1", "Item 1A", "Item 7", "Item 8"]
    by_label = dict(sections)
    assert by_label["Item 1"].startswith("Item 1. Business\nWe design chips.")
    assert "Item 1 of this report" in by_label["Item 1A"]
    assert by_label["Item 8"].endswith("Revenue | 2025: $100")
    assert "Item 7. | Management's Discussion and Analysis | Page: 20" in by_label[COVER]


def test_split_sections_loses_no_text():
    text = "\n".join(FILING)
    assert "\n".join(body for _, body in split_sections(text)) == text


def test_split_sections_without_headings_returns_the_whole_text():
    assert split_sections("Just some text.\nMore text.") == [(None, "Just some text.\nMore text.")]


# --- choosing a parser -------------------------------------------------------------------------


def test_structured_parser_is_the_default():
    assert get_settings().parser == "structured"
    assert get_parser("structured") is html_to_text
    assert get_parser("basic") is html_to_text_basic


def test_unknown_parser_is_an_error():
    with pytest.raises(ValueError, match="basic, structured"):
        get_parser("fancy")
