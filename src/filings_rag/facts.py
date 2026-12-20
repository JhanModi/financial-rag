"""The agent's two data tools over the facts database (xbrl.py): find a figure, and query it.

find_metrics searches the catalog, one entry per figure a company reports, by its words (BM25)
and its meaning (embeddings), fused by rank as in retrieval.py. run_sql runs one SELECT written
by the model. The model's SQL is untrusted, so the connection is read-only, an authorizer
allows only reads, one statement runs at a time, a query is stopped after two seconds, and at
most 30 rows come back.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from filings_rag.bm25 import BM25Index
from filings_rag.retrieval import reciprocal_rank_fusion

MAX_ROWS = 30
TIME_LIMIT_S = 2.0
# What a SELECT needs: reading tables and views, calling functions, recursive CTEs. Everything
# else (writes, PRAGMA, ATTACH, schema changes) is denied.
_ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
            sqlite3.SQLITE_RECURSIVE}  # fmt: skip

VIEW_SCHEMA = """\
financials(ticker, company, fiscal_year, period, concept, label, breakdown, segment, value, \
unit, filing_year)"""


class QueryError(ValueError):
    """The model's SQL was rejected or failed. The message goes back to the model."""


@dataclass
class Metric:
    ticker: str
    concept: str
    label: str | None
    breakdown: str | None
    segment: str | None
    unit: str
    years: list[int]

    def to_dict(self) -> dict:
        found = {"ticker": self.ticker, "concept": self.concept, "label": self.label}
        if self.segment:
            found |= {"breakdown": self.breakdown, "segment": self.segment}
        years = self.years
        contiguous = years == list(range(years[0], years[-1] + 1))
        span = f"{years[0]}-{years[-1]}" if contiguous and len(years) > 1 else years
        return found | {"unit": self.unit, "fiscal_years": span}


class FactsDB:
    def __init__(self, path: Path, vectors_path: Path | None = None, embedder=None):
        if not path.exists():
            raise FileNotFoundError(f"No facts database at {path}. Run `filings-rag build-facts`.")
        self.conn = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True,
                                    check_same_thread=False)  # fmt: skip
        self.catalog = [
            Metric(t, c, label, breakdown, segment, unit, [int(y) for y in years.split(",")])
            for t, c, label, breakdown, segment, unit, years in self.conn.execute(
                "SELECT ticker, concept, label, breakdown, segment, unit, years FROM catalog"
                " ORDER BY id"
            )
        ]
        texts = [text for (text,) in self.conn.execute("SELECT text FROM catalog ORDER BY id")]
        self.keywords = BM25Index(texts)
        self.embedder, self.vectors = None, None
        if embedder is not None and vectors_path is not None and vectors_path.exists():
            import numpy as np

            vectors = np.load(vectors_path)
            if len(vectors) == len(self.catalog):  # else the database was rebuilt without them
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                self.embedder, self.vectors = embedder, vectors / np.maximum(norms, 1e-9)
        self.conn.execute("PRAGMA query_only = ON")
        self.conn.set_authorizer(_authorize)

    def find(self, search: str, ticker: str | None = None, n: int = 8) -> list[Metric]:
        """The n catalog entries that best match `search`, only `ticker`'s if given."""
        keep = [i for i, m in enumerate(self.catalog) if ticker is None or m.ticker == ticker]
        if not keep or not search.strip():
            return []
        pool = max(50, n)
        allowed = set(keep)
        keyword = [i for i, _ in self.keywords.search(search, len(self.catalog)) if i in allowed]
        rankings = [[str(i) for i in keyword[:pool]]]
        if self.vectors is not None:
            import numpy as np

            [query] = self.embedder.query_embed(search)
            query = np.asarray(query, dtype=np.float32)
            scores = self.vectors[keep] @ (query / max(float(np.linalg.norm(query)), 1e-9))
            best = np.argsort(-scores)[:pool]
            rankings.append([str(keep[i]) for i in best])
        fused = reciprocal_rank_fusion(rankings)
        return [self.catalog[int(i)] for i, _ in fused[:n]]

    def query(self, sql: str) -> dict:
        """Run one read-only SELECT. {"columns", "rows", "truncated"}; QueryError if refused."""
        sql = sql.strip().rstrip(";").strip()
        if not sql:
            raise QueryError("The query is empty.")
        deadline = time.monotonic() + TIME_LIMIT_S
        self.conn.set_progress_handler(lambda: int(time.monotonic() > deadline), 1000)
        try:
            cursor = self.conn.execute(sql)
            rows = cursor.fetchmany(MAX_ROWS + 1)
        except sqlite3.Warning as exc:  # more than one statement
            raise QueryError(f"Run one statement at a time. ({exc})") from exc
        except sqlite3.DatabaseError as exc:
            if "interrupted" in str(exc):
                raise QueryError(
                    f"The query took over {TIME_LIMIT_S:g} s and was stopped."
                ) from exc
            if "not authorized" in str(exc):
                raise QueryError("Only SELECT queries can run.") from exc
            raise QueryError(str(exc)) from exc
        finally:
            self.conn.set_progress_handler(None, 0)
        columns = [d[0] for d in cursor.description or []]
        return {
            "columns": columns,
            "rows": [[_compact(v) for v in row] for row in rows[:MAX_ROWS]],
            "truncated": len(rows) > MAX_ROWS,
        }

    def close(self) -> None:
        self.conn.close()


def _authorize(action: int, *args) -> int:
    return sqlite3.SQLITE_OK if action in _ALLOWED else sqlite3.SQLITE_DENY


def _compact(value):
    """Whole floats as ints, others rounded, so results read like the filing's figures."""
    if isinstance(value, float):
        return int(value) if value.is_integer() and abs(value) < 1e15 else round(value, 4)
    return value
