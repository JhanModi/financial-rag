"""Turn a 10-K's HTML into clean text, and split that text into sections.

Two parsers, so you can measure what the better one buys you (set `parser` in config.py):

  basic       The first version: strips tags and joins table cells with " | ". Page headers,
              footers and page numbers stay in, and some tables come out one cell per line.
  structured  The default. The same cleanup, plus:
                - one line per table row, with "$", "%" and ")" cells merged into their numbers
                  and each number labelled with its column header:
                      Product | 2025: $63,946 | 2024: $64,773 | 2023: $64,699
                - running page headers, page footers and page numbers removed
                - sentences that run across a page break joined back together

split_sections() then cuts the text at headings like "Item 1A. Risk Factors".

To check the output, read data/processed/<TICKER>/<year>.txt after `filings-rag build-index`.
"""

from __future__ import annotations

import re
import unicodedata
import warnings
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

_HIDDEN_STYLE = re.compile(r"display\s*:\s*none", re.IGNORECASE)
_WHITESPACE = re.compile(r"\s+")
_CELL_RUNS = re.compile(r"(?:\s*\|\s*)+")
_HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]


def _load(html: str | bytes) -> BeautifulSoup:
    # EDGAR's inline XBRL filings are XHTML. The forgiving HTML parser reads them fine, so the
    # "this looks like XML" warning is expected. It is silenced here and nowhere else.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    # Inline XBRL filings keep machine-readable data in display:none blocks. It isn't prose.
    for tag in soup.find_all(style=_HIDDEN_STYLE):
        if not tag.decomposed:
            tag.decompose()
    return soup


def _clean_line(line: str) -> str:
    line = _WHITESPACE.sub(" ", line)
    line = _CELL_RUNS.sub(" | ", line)  # collapse runs of empty table cells
    return line.strip(" |")


def _clean_lines(lines: list[str]) -> list[str]:
    return [line for line in map(_clean_line, lines) if line]


# --- basic -------------------------------------------------------------------------------------


def html_to_text_basic(html: str | bytes) -> str:
    """The first parser. Kept as the baseline that `structured` is measured against."""
    soup = _load(html)
    for cell in soup.find_all(["td", "th"]):
        cell.insert_after(" | ")
    for tag in soup.find_all(["p", "div", "br", "tr", "li", "table", *_HEADINGS]):
        tag.insert_after("\n")
    text = unicodedata.normalize("NFKC", soup.get_text())  # also turns &nbsp; into plain spaces
    return "\n".join(_clean_lines(text.split("\n")))


# --- structured --------------------------------------------------------------------------------

PAGE_BREAK = "\f"
_PAGE_BREAK_STYLE = re.compile(r"(?:page-)?break-(before|after)\s*:\s*(?:always|page)", re.I)


def html_to_text(html: str | bytes) -> str:
    """The structured parser: what the rest of the pipeline uses by default."""
    soup = _load(html)
    # Every filing here marks page breaks with <hr style="page-break-after:always">. Marking
    # them lets us find each page's header and footer later.
    for tag in soup.find_all(style=_PAGE_BREAK_STYLE):
        marker = f"\n{PAGE_BREAK}\n"
        if _PAGE_BREAK_STYLE.search(tag["style"]).group(1).lower() == "before":
            tag.insert_before(marker)
        else:
            tag.insert_after(marker)
    for tag in soup.find_all(["p", "div", "br", "li", *_HEADINGS]):
        tag.insert_after("\n")
    for table in reversed(soup.find_all("table")):  # innermost first, in case any are nested
        table.replace_with(f"\n{_render_table(table)}\n")

    text = unicodedata.normalize("NFKC", soup.get_text())
    pages = [_clean_lines(page.split("\n")) for page in text.split(PAGE_BREAK)]
    return "\n".join(_join_pages(_strip_page_furniture(pages)))


# Tables. A cell's position is measured in grid columns, so colspan is accounted for: that is
# how a number finds the header above it.

_OPENERS = {"$", "\u20ac", "\u00a3", "\u00a5", "("}  # attach to the next cell: "$" + "63,946"
_CLOSERS = {"%", ")", "%)"}  # attach to the previous cell: "3" + "%"
_BULLETS = {"\u2022", "\u25e6", "\u25cf", "\u25aa", "\u25a0", "\u2023"}
_CURRENCY = "$\u20ac\u00a3\u00a5"
_VALUE = re.compile(  # "$63,946", "(4)%", "$(1,234)", "12.5", or a dash meaning zero
    rf"[{_CURRENCY}]?\(?[{_CURRENCY}]?[-+\u2212]?\d[\d,]*(?:\.\d+)?\)?%?\)?|[-\u2013\u2014]+"
)
_YEAR = re.compile(r"(?:19|20)\d{2}")


@dataclass(frozen=True)
class _Cell:
    start: int  # first grid column the cell covers
    end: int  # one past the last
    text: str
    anchor: int  # column of the cell's main part, used to look up its column header


def _render_table(table: Tag) -> str:
    rows = [cells for tr in table.find_all("tr") if (cells := _row_cells(tr))]
    if not rows:
        return ""
    first_column = min(row[0].start for row in rows)
    header: list[list[_Cell]] = []  # the rows of column headings that apply to the data below
    lines, seen_data = [], False
    for row in rows:
        if _is_data_row(row, first_column):
            seen_data = True
            lines.append(_render_data_row(row, header, first_column))
            continue
        if len(row) > 1 or row[0].start > first_column:  # a row of column headings
            if seen_data:  # a new set of headings further down the same table
                header, seen_data = [], False
            header.append(row)
        lines.append(" | ".join(cell.text for cell in row))
    return "\n".join(lines)


def _row_cells(tr: Tag) -> list[_Cell]:
    cells, column = [], 0
    for td in tr.find_all(["td", "th"], recursive=False):
        span = _colspan(td)
        text = _WHITESPACE.sub(" ", unicodedata.normalize("NFKC", td.get_text())).strip()
        if text:
            cells.append(_Cell(column, column + span, text, column))
        column += span
    return _merge_fragments(cells)


def _colspan(td: Tag) -> int:
    try:
        return max(1, int(td.get("colspan", 1)))
    except (TypeError, ValueError):
        return 1


def _merge_fragments(cells: list[_Cell]) -> list[_Cell]:
    """Filings put "$", "%" and ")" in cells of their own. Glue them to their numbers."""
    merged: list[_Cell] = []
    for cell in cells:
        prev = merged[-1] if merged else None
        if prev and prev.text in _OPENERS:
            merged[-1] = _Cell(prev.start, cell.end, prev.text + cell.text, cell.anchor)
        elif prev and cell.text in _CLOSERS:
            merged[-1] = _Cell(prev.start, cell.end, prev.text + cell.text, prev.anchor)
        elif prev and prev.text in _BULLETS:
            merged[-1] = _Cell(prev.start, cell.end, f"{prev.text} {cell.text}", cell.anchor)
        else:
            merged.append(cell)
    return merged


def _is_value(text: str) -> bool:
    return bool(_VALUE.fullmatch(text))


def _is_row_label(index: int, cell: _Cell, first_column: int) -> bool:
    return index == 0 and cell.start == first_column


def _is_data_row(row: list[_Cell], first_column: int) -> bool:
    """A row with at least one number in it, not counting its label or bare years (2025)."""
    return any(
        _is_value(cell.text) and not _YEAR.fullmatch(cell.text)
        for i, cell in enumerate(row)
        if not _is_row_label(i, cell, first_column)
    )


def _render_data_row(row: list[_Cell], header: list[list[_Cell]], first_column: int) -> str:
    parts = []
    for i, cell in enumerate(row):
        label = ""
        if _is_value(cell.text) and not _is_row_label(i, cell, first_column):
            label = _column_label(header, cell.anchor, first_column)
        parts.append(f"{label}: {cell.text}" if label else cell.text)
    return " | ".join(parts)


def _column_label(header: list[list[_Cell]], column: int, first_column: int) -> str:
    # Headings in the first column ("Year Ended June 30,", "(In millions)") describe the
    # whole table, not one column. They stay in the text as their own line instead.
    words = [
        cell.text
        for row in header
        for cell in row
        if cell.start > first_column and cell.start <= column < cell.end
    ]
    return " ".join(words).rstrip(":")


# Page furniture: running headers, footers and page numbers, repeated on every page.

_EDGE_LINES = 4  # how many lines at the top and bottom of a page can be furniture
_MIN_PAGES = 3  # a line has to repeat on at least this many pages to count as furniture
_PAGE_NUMBER = re.compile(r"(?:page\s+)?(?:[a-z]-)?\d{1,3}\.?", re.IGNORECASE)
_RUNNING_HEADER = re.compile(
    r"part\s+[ivx]+|item\s+\d{1,2}[a-c]?(?:\s*(?:,|and|&)\s*\d{1,2}[a-c]?)*", re.IGNORECASE
)  # "PART II", "Item 7" and "Item 2, 3, 4" with no title: real headings have a title
_NEVER_FURNITURE = re.compile(r"[$%]|\bin (?:millions|thousands|billions)\b", re.IGNORECASE)
_DIGITS = re.compile(r"\d+")


def _shape(line: str) -> str:
    # "Apple Inc. | 2024 Form 10-K | 21" and "... | 22" are the same footer on different pages.
    return _DIGITS.sub("#", line)


def _strip_page_furniture(pages: list[list[str]]) -> list[list[str]]:
    if len(pages) < _MIN_PAGES:
        return pages
    tops, bottoms = Counter(), Counter()
    for lines in pages:
        tops.update({_shape(line) for line in lines[:_EDGE_LINES]})
        bottoms.update({_shape(line) for line in lines[-_EDGE_LINES:]})

    def furniture(line: str, seen: Counter) -> bool:
        if len(line) > 100 or _NEVER_FURNITURE.search(line):
            return False
        return seen[_shape(line)] >= _MIN_PAGES or bool(_PAGE_NUMBER.fullmatch(line))

    kept = []
    for lines in pages:
        # Peel from the edges inwards, and stop at the first line that is real content.
        start, end = 0, len(lines)
        while start < min(end, _EDGE_LINES) and (
            furniture(lines[start], tops) or _RUNNING_HEADER.fullmatch(lines[start])
        ):
            start += 1
        while end > max(start, len(lines) - _EDGE_LINES) and furniture(lines[end - 1], bottoms):
            end -= 1
        kept.append(lines[start:end])
    return kept


def _join_pages(pages: list[list[str]]) -> list[str]:
    """Join the pages, re-joining a sentence that a page break cut in two."""
    lines: list[str] = []
    for page in pages:
        if lines and page and _continues(lines[-1], page[0]):
            lines[-1] = f"{lines[-1]} {page[0]}"
            page = page[1:]
        lines.extend(page)
    return lines


def _continues(prev: str, nxt: str) -> bool:
    is_table = " | " in prev or " | " in nxt
    return not is_table and nxt[0].islower() and prev[-1] not in ".!?:;"


# --- choosing a parser -------------------------------------------------------------------------

PARSERS: dict[str, Callable[[str | bytes], str]] = {
    "basic": html_to_text_basic,
    "structured": html_to_text,
}


def get_parser(name: str) -> Callable[[str | bytes], str]:
    try:
        return PARSERS[name]
    except KeyError:
        raise ValueError(f"Unknown parser {name!r}. Choose one of: {', '.join(PARSERS)}") from None


# --- sections ----------------------------------------------------------------------------------

ITEMS = (
    "1", "1A", "1B", "1C", "2", "3", "4",  # Part I
    "5", "6", "7", "7A", "8", "9", "9A", "9B", "9C",  # Part II
    "10", "11", "12", "13", "14",  # Part III
    "15", "16",  # Part IV
)  # fmt: skip
COVER = "Cover"  # everything before Item 1: cover page, table of contents, forward-looking notes
_ORDER = {item: i for i, item in enumerate(ITEMS)}
_HEADING = re.compile(r"item\s*(\d{1,2}[a-c]?)\b\s*[.:\u2013\u2014-]?\s*\|?\s*(.*)", re.IGNORECASE)
_MAX_HEADING = 200


def split_sections(text: str) -> list[tuple[str | None, str]]:
    """Split a 10-K into (section, text) pairs: ("Cover", ...), ("Item 1", ...), ("Item 1A", ...).

    The table of contents repeats every heading near the top, so the first match for an item
    is often the wrong one. Instead:
      1. Find every line that looks like an item heading.
      2. Anchor on the "Item 1" heading followed by the most text. A table-of-contents entry is
         followed by one line before the next entry; the real Item 1 by many pages.
      3. From there, take each heading whose item comes later in the 10-K's fixed order. That
         skips repeats and cross-references back to earlier items.
    Returns [(None, text)] if no headings are found.
    """
    lines = text.split("\n")
    found = [(i, item) for i in range(len(lines)) if (item := _heading_item(lines, i))]
    if not found:
        return [(None, text)]

    offsets = [0]
    for line in lines:
        offsets.append(offsets[-1] + len(line) + 1)

    def chars_until_next(k: int) -> int:
        end = found[k + 1][0] if k + 1 < len(found) else len(lines)
        return offsets[end] - offsets[found[k][0]]

    item_1 = [k for k, (_, item) in enumerate(found) if item == "1"] or range(len(found))
    anchor = max(item_1, key=chars_until_next)
    chosen = [found[anchor]]
    for line_no, item in found[anchor + 1 :]:
        if _ORDER[item] > _ORDER[chosen[-1][1]]:
            chosen.append((line_no, item))

    sections: list[tuple[str | None, str]] = []
    if chosen[0][0] > 0:
        sections.append((COVER, "\n".join(lines[: chosen[0][0]])))
    for k, (line_no, item) in enumerate(chosen):
        end = chosen[k + 1][0] if k + 1 < len(chosen) else len(lines)
        sections.append((f"Item {item}", "\n".join(lines[line_no:end])))
    return sections


def _heading_item(lines: list[str], i: int) -> str | None:
    """The item number if lines[i] is a heading like "Item 7. Management's Discussion..."."""
    match = _HEADING.fullmatch(lines[i]) if len(lines[i]) <= _MAX_HEADING else None
    if not match or match.group(1).upper() not in _ORDER:
        return None
    title = match.group(2).strip(" |")
    if not title and i + 1 < len(lines) and not _HEADING.fullmatch(lines[i + 1]):
        title = lines[i + 1]  # the title is on its own line
    # Real headings have a capitalised title. "Item 7 of this report" doesn't.
    if title[:1].isupper() or title.startswith("["):
        return match.group(1).upper()
    return None
