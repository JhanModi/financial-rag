import pytest

from filings_rag import facts as facts_module
from filings_rag.facts import FactsDB, QueryError


@pytest.fixture
def db(facts_settings):
    database = FactsDB(facts_settings.facts_path)
    yield database
    database.close()


def test_a_select_returns_columns_and_rows(db):
    result = db.query(
        "SELECT fiscal_year, value FROM financials WHERE concept = 'amzn:FulfillmentExpense'"
        " ORDER BY fiscal_year;"
    )
    assert result == {
        "columns": ["fiscal_year", "value"],
        "rows": [[2024, 98505], [2025, 109074]],
        "truncated": False,
    }


def test_arithmetic_runs_in_sql(db):
    sql = """SELECT (SELECT value FROM financials WHERE concept = 'us-gaap:InventoryNet'
                     AND fiscal_year = 2025)
                  - (SELECT value FROM financials WHERE concept = 'us-gaap:InventoryNet'
                     AND fiscal_year = 2024) AS change"""
    assert db.query(sql)["rows"] == [[4325]]


@pytest.mark.parametrize(
    ("sql", "message"),
    [
        ("DELETE FROM facts", "Only SELECT"),
        ("UPDATE facts SET value = 0", "Only SELECT"),
        ("DROP VIEW financials", "Only SELECT"),
        ("PRAGMA table_info(facts)", "Only SELECT"),
        ("ATTACH DATABASE 'other.db' AS other", "Only SELECT"),
        ("SELECT 1; DELETE FROM facts", "one statement"),
        ("SELECT * FROM nowhere", "no such table"),
        ("", "empty"),
    ],
)
def test_anything_but_one_select_is_refused(db, sql, message):
    with pytest.raises(QueryError, match=message):
        db.query(sql)
    assert db.query("SELECT count(*) FROM facts")["rows"][0][0] > 0  # nothing changed


def test_a_runaway_query_is_stopped(db, monkeypatch):
    monkeypatch.setattr(facts_module, "TIME_LIMIT_S", 0.2)
    endless = "WITH RECURSIVE n(i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n) SELECT max(i) FROM n"
    with pytest.raises(QueryError, match="stopped"):
        db.query(endless)


def test_results_are_capped(db, monkeypatch):
    monkeypatch.setattr(facts_module, "MAX_ROWS", 2)
    result = db.query("SELECT concept FROM facts")
    assert len(result["rows"]) == 2 and result["truncated"]


def test_find_matches_the_filing_wording(db):
    [first, *_] = db.find("fulfillment costs", "AMZN")
    assert first.concept == "amzn:FulfillmentExpense"
    assert first.to_dict() == {
        "ticker": "AMZN",
        "concept": "amzn:FulfillmentExpense",
        "label": "Fulfillment",
        "unit": "USD millions",
        "fiscal_years": "2024-2025",
    }
    [aws, *_] = db.find("AWS revenue")
    assert aws.to_dict()["segment"] == "Amazon Web Services Segment"
    assert db.find("fulfillment", "AAPL") == []
    assert db.find("   ") == []


def test_a_missing_database_says_how_to_build_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="build-facts"):
        FactsDB(tmp_path / "facts.sqlite")
