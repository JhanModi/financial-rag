import zlib

import numpy as np
import pytest

from filings_rag.config import get_settings


class FakeEmbedder:
    """Deterministic random vectors, so the tests need no model download. The same text always
    gets the same vector, whether it's embedded as a passage or as a query."""

    embedding_size = 8

    def vector(self, text: str) -> np.ndarray:
        return np.random.default_rng(zlib.crc32(text.encode())).normal(size=self.embedding_size)

    def passage_embed(self, texts, **kwargs):
        return (self.vector(text) for text in texts)

    def query_embed(self, query, **kwargs):
        return iter([self.vector(query)])


@pytest.fixture
def embedder():
    return FakeEmbedder()


@pytest.fixture
def settings(tmp_path):
    # No reranker: it's a real model download. The reranking tests turn on a fake one.
    return get_settings(root=tmp_path, reranker="")


# Inline XBRL: two small Amazon-like 10-Ks, for the facts database (xbrl.py, facts.py, agent.py)

_IX_HEAD = """<?xml version="1.0" encoding="utf-8"?>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:ix="http://www.xbrl.org/2013/inlineXBRL"
 xmlns:xbrli="http://www.xbrl.org/2003/instance" xmlns:xbrldi="http://xbrl.org/2006/xbrldi">
<body><div style="display:none"><ix:header><ix:resources>
<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>
<xbrli:unit id="usdPerShare"><xbrli:divide>
 <xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unitNumerator>
 <xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure></xbrli:unitDenominator>
</xbrli:divide></xbrli:unit>
"""


def _context(cid: str, start: str | None, end: str, member: str | None = None) -> str:
    segment = (
        "<xbrli:segment><xbrldi:explicitMember dimension="
        f'"us-gaap:StatementBusinessSegmentsAxis">{member}</xbrldi:explicitMember></xbrli:segment>'
        if member
        else ""
    )
    period = (
        f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>"
        if start
        else f"<xbrli:instant>{end}</xbrli:instant>"
    )
    return (
        f'<xbrli:context id="{cid}"><xbrli:entity><xbrli:identifier scheme="x">1'
        f"</xbrli:identifier>{segment}</xbrli:entity><xbrli:period>{period}</xbrli:period>"
        "</xbrli:context>\n"
    )


def _fact(name: str, context: str, text: str, unit: str = "usd", **attrs: str) -> str:
    extra = "".join(f' {key}="{value}"' for key, value in attrs.items())
    return (
        f'<ix:nonFraction name="{name}" contextRef="{context}" unitRef="{unit}"{extra}>'
        f"{text}</ix:nonFraction>"
    )


def _row(label: str, *cells: str) -> str:
    return f"<tr><td>{label}</td>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>"


M = {"scale": "6", "decimals": "-6", "format": "ixt:num-dot-decimal"}
INVENTORY = "us-gaap:InventoryNet"
FULFILLMENT = "amzn:FulfillmentExpense"

FILING_2025 = (
    _IX_HEAD
    + _context("fy25", "2025-01-01", "2025-12-31")
    + _context("fy24", "2024-01-01", "2024-12-31")
    + _context("end25", None, "2025-12-31")
    + _context("end24", None, "2024-12-31")
    + _context("q4", "2025-10-01", "2025-12-31")
    + _context("aws25", "2025-01-01", "2025-12-31", "amzn:AmazonWebServicesSegmentMember")
    + "</ix:resources></ix:header></div><table>"
    + _row(
        "Inventories",
        "$",
        _fact(INVENTORY, "end25", "38,325", **M),
        _fact(INVENTORY, "end24", "34,214", **M),
    )  # fmt: skip
    + _row(
        "Fulfillment (1)",
        _fact(FULFILLMENT, "fy25", "109,074", **M),
        _fact(FULFILLMENT, "fy24", "98,505", **M),
    )  # fmt: skip
    + _row(
        "Other income (expense), net",
        _fact("us-gaap:OtherNonoperatingIncomeExpense", "fy25", "1,250", sign="-", **M),
    )
    + _row(
        "Restructuring",
        _fact(
            "us-gaap:RestructuringCharges", "fy25", "&#8212;", scale="6", format="ixt:fixed-zero"
        ),
    )
    + _row("AWS", _fact("us-gaap:Revenues", "aws25", "128,725", **M))
    + _row(
        "Diluted earnings per share",
        _fact("us-gaap:EarningsPerShareDiluted", "fy25", "7.17", unit="usdPerShare", decimals="2"),
    )
    + _row("Fourth quarter", _fact("us-gaap:Revenues", "q4", "213,386", **M))
    + "</table>"
    # The same inventory figure again, in prose and in billions: one fact, not two.
    + f"<p>Inventories were ${_fact(INVENTORY, 'end25', '38.3', scale='9')} billion.</p>"
    + "</body></html>"
)

# The year before, which reported FY2024's inventory as 34,000; FY2025's 10-K restated it.
FILING_2024 = (
    _IX_HEAD
    + _context("end24", None, "2024-12-31")
    + "</ix:resources></ix:header></div><table>"
    + _row("Inventories", _fact(INVENTORY, "end24", "34,000", **M))
    + "</table></body></html>"
)


def write_filing(root, ticker: str, year: int, report_date: str, html: str):
    import json

    folder = root / "data" / "raw" / ticker
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"ticker": ticker, "fiscal_year": year, "form": "10-K", "cik": 1, "accession": "x",
            "filing_date": report_date, "report_date": report_date, "url": "x"}  # fmt: skip
    (folder / f"{year}_10-K.json").write_text(json.dumps(meta), encoding="utf-8")
    path = folder / f"{year}_10-K.htm"
    path.write_text(html, encoding="utf-8")
    return path


@pytest.fixture
def facts_settings(tmp_path):
    """Settings whose facts database holds the two filings above (Amazon, FY2024 and FY2025)."""
    from filings_rag.xbrl import build_facts

    settings = get_settings(root=tmp_path, reranker="")
    write_filing(tmp_path, "AMZN", 2025, "2025-12-31", FILING_2025)
    write_filing(tmp_path, "AMZN", 2024, "2024-12-31", FILING_2024)
    build_facts(settings)
    return settings
