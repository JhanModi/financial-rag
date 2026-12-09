"""Download 10-K filings from SEC EDGAR.

EDGAR's fair-access rules: identify yourself in the User-Agent header and stay under
10 requests per second. https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import json
import time
from collections.abc import Iterable
from pathlib import Path

import httpx

from filings_rag.config import Settings
from filings_rag.schema import Filing

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"
REQUEST_INTERVAL_S = 0.15


def select_10k_filings(
    submissions: dict, ticker: str, cik: int, years: Iterable[int]
) -> list[dict]:
    """Pick original 10-Ks (not 10-K/A amendments) whose fiscal period ends in one of `years`.

    Only the "recent" block is searched (about the last 1,000 filings, newest first). That
    covers several years for most companies. Older filings are paged out to
    submissions["filings"]["files"].
    """
    recent = submissions["filings"]["recent"]
    wanted = set(years)
    picked: dict[int, dict] = {}
    for i, form in enumerate(recent["form"]):
        report_date = recent["reportDate"][i]
        if form != "10-K" or not report_date:
            continue
        fiscal_year = int(report_date[:4])
        if fiscal_year not in wanted or fiscal_year in picked:
            continue  # newest first, so the first match for a year is the latest filing
        accession = recent["accessionNumber"][i]
        picked[fiscal_year] = {
            "ticker": ticker,
            "fiscal_year": fiscal_year,
            "form": form,
            "cik": cik,
            "accession": accession,
            "filing_date": recent["filingDate"][i],
            "report_date": report_date,
            "url": ARCHIVE_URL.format(
                cik=cik,
                accession=accession.replace("-", ""),
                document=recent["primaryDocument"][i],
            ),
        }
    return [picked[year] for year in sorted(picked)]


def download_filings(settings: Settings) -> list[Filing]:
    """Download every configured ticker/year into data/raw. Skips files already on disk."""
    if not settings.sec_user_agent.strip():
        raise SystemExit(
            "Set SEC_USER_AGENT in .env, e.g. 'Your Name you@example.com'. "
            "EDGAR blocks requests that don't identify the sender."
        )
    headers = {"User-Agent": settings.sec_user_agent}
    with httpx.Client(headers=headers, timeout=30.0, follow_redirects=True) as client:
        for ticker, cik in _lookup_ciks(client, settings.tickers).items():
            submissions = _get(client, SUBMISSIONS_URL.format(cik=cik)).json()
            found = select_10k_filings(submissions, ticker, cik, settings.years)
            missing = sorted(set(settings.years) - {meta["fiscal_year"] for meta in found})
            if missing:
                print(f"{ticker}: no 10-K found for fiscal year(s) {missing}")
            for meta in found:
                _save_filing(client, settings.raw_dir, meta)
    return load_filings(settings.raw_dir)


def load_filings(raw_dir: Path) -> list[Filing]:
    """Filings already downloaded to raw_dir."""
    filings = []
    for meta_path in sorted(raw_dir.glob("*/*_10-K.json")):
        html_path = meta_path.with_suffix(".htm")
        if html_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            filings.append(Filing(**meta, path=html_path))
    return filings


def _save_filing(client: httpx.Client, raw_dir: Path, meta: dict) -> None:
    label = f"{meta['ticker']} FY{meta['fiscal_year']}"
    html_path = raw_dir / meta["ticker"] / f"{meta['fiscal_year']}_10-K.htm"
    meta_path = html_path.with_suffix(".json")
    if html_path.exists() and meta_path.exists():
        print(f"{label}: already downloaded")
        return
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_bytes(_get(client, meta["url"]).content)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{label}: saved {html_path.name} (filed {meta['filing_date']})")


def _lookup_ciks(client: httpx.Client, tickers: Iterable[str]) -> dict[str, int]:
    rows = _get(client, TICKERS_URL).json().values()
    by_ticker = {row["ticker"].upper(): int(row["cik_str"]) for row in rows}
    missing = [t for t in tickers if t.upper() not in by_ticker]
    if missing:
        raise SystemExit(f"EDGAR doesn't know these tickers: {missing}")
    return {t: by_ticker[t.upper()] for t in tickers}


def _get(client: httpx.Client, url: str) -> httpx.Response:
    response = client.get(url)
    response.raise_for_status()
    time.sleep(REQUEST_INTERVAL_S)
    return response
