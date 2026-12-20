"""Financial facts from the inline XBRL in each 10-K, in a SQLite database the agent queries.

Every figure in a 10-K's financial statements is tagged in the HTML itself (inline XBRL): a
concept such as us-gaap:InventoryNet, a period, a unit, a scale, and for a breakdown a member on
a dimension, such as AWS on the segment axis. EDGAR's companyfacts API serves the same facts but
leaves out the breakdowns, so this reads the tags from the filings already in data/raw/,
offline.

Each fact keeps its row label from the filing's table ("Inventories", "Fulfillment"), so a
search in a reader's words finds the concept. The filings are untrusted input: the XML parser
resolves no entities and fetches nothing.
"""

from __future__ import annotations

import json
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path

from lxml import etree

from filings_rag.config import Settings
from filings_rag.generation import COMPANIES

IX = "http://www.xbrl.org/2013/inlineXBRL"
XBRLI = "http://www.xbrl.org/2003/instance"
XBRLDI = "http://xbrl.org/2006/xbrldi"
XHTML = "http://www.w3.org/1999/xhtml"
NIL = "{http://www.w3.org/2001/XMLSchema-instance}nil"
NS = {"xbrli": XBRLI}

_NUMBER_WORDS = "zero one two three four five six seven eight nine ten eleven twelve".split()
_WORDS = {"no": 0, "none": 0} | {word: n for n, word in enumerate(_NUMBER_WORDS)}


@dataclass(frozen=True)
class Fact:
    ticker: str
    filing_year: int  # the 10-K it came from
    concept: str  # e.g. "us-gaap:InventoryNet"
    value: float  # scaled and signed: dollars, not the table's millions
    unit: str  # "USD", "shares", "USD/shares", "pure", ...
    start: str | None  # ISO date; None for a balance at an instant
    end: str  # ISO date: the instant, or the period's last day
    dims: str  # "axis=member" pairs, sorted, joined by "; "; "" for a company-wide figure
    labels: tuple[str, ...] = ()  # the row labels it appears under in the filing
    decimals: str | None = None


def parse_facts(path: Path, ticker: str, filing_year: int) -> list[Fact]:
    """Every numeric fact in one inline XBRL filing, once each (statements repeat figures)."""
    parser = etree.XMLParser(huge_tree=True, recover=True, resolve_entities=False, no_network=True)
    root = etree.parse(str(path), parser).getroot()
    contexts = _contexts(root)
    units = _units(root)
    facts: dict[tuple, Fact] = {}
    for el in root.iter(f"{{{IX}}}nonFraction"):
        context = contexts.get(el.get("contextRef", ""))
        unit = units.get(el.get("unitRef", ""), el.get("unitRef", ""))
        value = _number(el)
        if context is None or value is None or not el.get("name"):
            continue
        start, end, dims = context
        key = (el.get("name"), start, end, dims, unit)
        label = _row_label(el)
        if key in facts:  # the same figure again, in another statement or note
            if label and label not in facts[key].labels and len(facts[key].labels) < 3:
                facts[key] = replace(facts[key], labels=facts[key].labels + (label,))
            continue
        facts[key] = Fact(
            ticker=ticker,
            filing_year=filing_year,
            concept=el.get("name"),
            value=value,
            unit=unit,
            start=start,
            end=end,
            dims=dims,
            labels=(label,) if label else (),
            decimals=el.get("decimals"),
        )
    return list(facts.values())


def _contexts(root) -> dict[str, tuple[str | None, str, str]]:
    """Context id -> (start, end, dims)."""
    found = {}
    for ctx in root.iter(f"{{{XBRLI}}}context"):
        period = ctx.find("xbrli:period", NS)
        if period is None:
            continue
        instant = period.findtext("xbrli:instant", namespaces=NS)
        if instant:
            start, end = None, instant.strip()
        else:
            start = (period.findtext("xbrli:startDate", namespaces=NS) or "").strip() or None
            end = (period.findtext("xbrli:endDate", namespaces=NS) or "").strip()
        if not end:
            continue
        members = [
            f"{m.get('dimension')}={(m.text or '').strip()}"
            for m in ctx.iter(f"{{{XBRLDI}}}explicitMember")
        ]
        members += [
            f"{m.get('dimension')}={' '.join(''.join(m.itertext()).split())}"
            for m in ctx.iter(f"{{{XBRLDI}}}typedMember")
        ]
        found[ctx.get("id")] = (start, end, "; ".join(sorted(members)))
    return found


def _units(root) -> dict[str, str]:
    """Unit id -> a readable unit: "USD", "shares", "USD/shares"."""

    def measures(el, path: str) -> str:
        return "*".join((m.text or "").strip().split(":")[-1] for m in el.iterfind(path, NS))

    found = {}
    for unit in root.iter(f"{{{XBRLI}}}unit"):
        numerator = measures(unit, "xbrli:divide/xbrli:unitNumerator/xbrli:measure")
        if numerator:
            denominator = measures(unit, "xbrli:divide/xbrli:unitDenominator/xbrli:measure")
            found[unit.get("id")] = f"{numerator}/{denominator}"
        else:
            found[unit.get("id")] = measures(unit, "xbrli:measure")
    return found


def _number(el) -> float | None:
    """The fact's value, scaled and signed, or None if it isn't a plain number."""
    if el.get(NIL) == "true":
        return None
    fmt = (el.get("format") or "").split(":")[-1].replace("-", "")
    text = " ".join("".join(el.itertext()).split())
    try:
        if fmt == "fixedzero":
            value = 0.0
        elif fmt in ("numdotdecimal", ""):
            value = float(text.replace(",", "").replace(" ", ""))
        elif fmt == "numcommadecimal":
            value = float(text.replace(".", "").replace(" ", "").replace(",", "."))
        elif fmt == "numwordsen" and text.lower() in _WORDS:
            value = float(_WORDS[text.lower()])
        else:
            return None
        value *= 10 ** int(el.get("scale") or 0)
    except ValueError:
        return None
    return -value if el.get("sign") == "-" else value


_FOOTNOTE = re.compile(r"\s*\(\s*[a-z0-9]\s*\)\s*$|\s*\*+\s*$")


def _row_label(el) -> str | None:
    """The text of the first cell with words in the fact's table row: its line item."""
    row = next(el.iterancestors(f"{{{XHTML}}}tr"), None)
    if row is None:
        return None
    for cell in row:
        if cell.tag not in (f"{{{XHTML}}}td", f"{{{XHTML}}}th"):
            continue
        text = " ".join("".join(cell.itertext()).split())
        if re.search("[A-Za-z]{2}", text):
            text = _FOOTNOTE.sub("", text).rstrip(":").strip()
            return text[:120] or None
    return None


# Fiscal years


def fiscal_period(start: str | None, end: str, report_date: date, filing_year: int):
    """(fiscal_year, "year" | "year_end") for a full fiscal year or a balance at a fiscal year's
    end, counted back from the filing's own year end; (None, None) for anything else, such as a
    quarter or a balance mid-year. Years of 52 or 53 weeks (Apple, NVIDIA) end within a few days
    of a year apart."""
    end_date = date.fromisoformat(end)
    back = (report_date - end_date).days / 365.25
    years = round(back)
    if years < 0 or abs(back - years) * 365.25 > 10:
        return None, None
    fiscal_year = filing_year - years
    if start is None:
        return fiscal_year, "year_end"
    days = (end_date - date.fromisoformat(start)).days + 1
    return (fiscal_year, "year") if 350 <= days <= 380 else (None, None)


# Readable names


def words(name: str) -> str:
    """ "AmazonWebServicesSegmentMember" -> "Amazon Web Services Segment"."""
    name = name.split(":")[-1].removesuffix("Member").removesuffix("Axis")
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", name)


def readable_dims(dims: str) -> tuple[str | None, str | None]:
    """(breakdown, segment): the axes and members in words, or (None, None) for a total."""
    if not dims:
        return None, None
    pairs = [pair.split("=", 1) for pair in dims.split("; ")]
    return " / ".join(words(a) for a, _ in pairs), " / ".join(words(m) for _, m in pairs)


# The database

SCHEMA = """
CREATE TABLE facts (
    ticker TEXT NOT NULL,
    company TEXT NOT NULL,
    filing_year INTEGER NOT NULL,
    fiscal_year INTEGER,
    period TEXT,
    concept TEXT NOT NULL,
    label TEXT,
    breakdown TEXT,
    segment TEXT,
    dims TEXT NOT NULL,
    value REAL NOT NULL,
    unit TEXT NOT NULL,
    start_date TEXT,
    end_date TEXT NOT NULL,
    decimals TEXT,
    first_report INTEGER NOT NULL
);
CREATE INDEX facts_lookup ON facts (ticker, concept, fiscal_year);
-- What the agent queries: full fiscal years and year-end balances, each as first reported.
-- Dollar amounts in millions, as the statements show them, so the model never converts.
CREATE VIEW financials AS
SELECT ticker, company, fiscal_year, period, concept, label, breakdown, segment,
       CASE WHEN unit = 'USD' THEN value / 1000000.0 ELSE value END AS value,
       CASE WHEN unit = 'USD' THEN 'USD millions' ELSE unit END AS unit,
       filing_year
FROM facts
WHERE first_report = 1 AND fiscal_year IS NOT NULL;
-- One row per figure the agent can look for, with the words find_metrics searches.
CREATE TABLE catalog (
    id INTEGER PRIMARY KEY,
    ticker TEXT NOT NULL,
    concept TEXT NOT NULL,
    label TEXT,
    breakdown TEXT,
    segment TEXT,
    unit TEXT NOT NULL,
    years TEXT NOT NULL,
    text TEXT NOT NULL
);
"""


def build_facts(settings: Settings, embedder=None) -> dict:
    """Parse every downloaded 10-K's XBRL into settings.facts_path, and embed the catalog."""
    filings = []
    for meta_path in sorted(settings.raw_dir.glob("*/*_10-K.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta["ticker"] in settings.tickers and meta["fiscal_year"] in settings.years:
            filings.append((meta, meta_path.with_suffix(".htm")))
    if not filings:
        raise SystemExit(f"No filings in {settings.raw_dir}. Run `filings-rag download` first.")

    rows = []
    for meta, html_path in filings:
        facts = parse_facts(html_path, meta["ticker"], meta["fiscal_year"])
        report_date = date.fromisoformat(meta["report_date"])
        for fact in facts:
            year, period = fiscal_period(fact.start, fact.end, report_date, fact.filing_year)
            rows.append((fact, year, period))
        print(f"  {meta['ticker']} FY{meta['fiscal_year']}: {len(facts):,} facts")

    # A fiscal year's figure appears in its own 10-K and again, as a comparative, in later ones.
    # Keep the first report: the figure as the company first stated it.
    first: dict[tuple, int] = {}
    for fact, year, period in rows:
        if year is not None:
            key = (fact.ticker, fact.concept, fact.dims, fact.unit, year, period)
            first[key] = min(first.get(key, fact.filing_year), fact.filing_year)

    path = settings.facts_path
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.unlink(missing_ok=True)
    conn = sqlite3.connect(temp)
    conn.executescript(SCHEMA)
    records = []
    for fact, year, period in rows:
        key = (fact.ticker, fact.concept, fact.dims, fact.unit, year, period)
        breakdown, segment = readable_dims(fact.dims)
        records.append((
            fact.ticker, COMPANIES.get(fact.ticker, fact.ticker), fact.filing_year, year, period,
            fact.concept, " / ".join(fact.labels) or None, breakdown, segment, fact.dims,
            fact.value, fact.unit, fact.start, fact.end, fact.decimals,
            int(year is not None and first[key] == fact.filing_year),
        ))  # fmt: skip
    conn.executemany(f"INSERT INTO facts VALUES ({', '.join('?' * 16)})", records)
    catalog = _catalog(conn)
    conn.executemany("INSERT INTO catalog VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", catalog)
    conn.commit()
    conn.close()
    temp.replace(path)

    if embedder is not None:
        import numpy as np

        vectors = np.array(list(embedder.passage_embed([row[-1] for row in catalog])))
        np.save(settings.facts_vectors_path, vectors.astype(np.float32))
    summary = {"filings": len(filings), "facts": len(records), "catalog": len(catalog)}
    print(f"{summary['facts']:,} facts, {summary['catalog']:,} searchable figures in {path}")
    return summary


def _catalog(conn: sqlite3.Connection) -> list[tuple]:
    """One entry per (company, concept, breakdown) in the financials view."""
    groups: dict[tuple, dict] = defaultdict(lambda: {"labels": [], "years": set()})
    query = """SELECT ticker, concept, breakdown, segment, unit, label, fiscal_year
               FROM financials ORDER BY ticker, concept, segment, fiscal_year"""
    for ticker, concept, breakdown, segment, unit, label, year in conn.execute(query):
        group = groups[(ticker, concept, breakdown, segment, unit)]
        group["years"].add(year)
        for part in (label or "").split(" / "):
            if part and part not in group["labels"]:
                group["labels"].append(part)
    entries = []
    for n, ((ticker, concept, breakdown, segment, unit), group) in enumerate(groups.items(), 1):
        label = " / ".join(group["labels"][:3]) or None
        company = COMPANIES.get(ticker, ticker)
        text = " | ".join(
            part for part in (company, label, words(concept), breakdown, segment) if part
        )
        years = ",".join(str(y) for y in sorted(group["years"]))
        entries.append((n, ticker, concept, label, breakdown, segment, unit, years, text))
    return entries
