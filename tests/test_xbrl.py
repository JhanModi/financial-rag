import sqlite3
from datetime import date

from conftest import FILING_2025, write_filing

from filings_rag.xbrl import fiscal_period, parse_facts, readable_dims, words


def facts_by_concept(tmp_path):
    path = write_filing(tmp_path, "AMZN", 2025, "2025-12-31", FILING_2025)
    facts = parse_facts(path, "AMZN", 2025)
    return facts, {(f.concept, f.end, f.start, f.dims): f for f in facts}


def test_values_are_scaled_signed_and_read_in_their_format(tmp_path):
    _, by = facts_by_concept(tmp_path)
    assert by[("us-gaap:InventoryNet", "2025-12-31", None, "")].value == 38_325_000_000
    other = by[("us-gaap:OtherNonoperatingIncomeExpense", "2025-12-31", "2025-01-01", "")]
    assert other.value == -1_250_000_000  # sign="-"
    zero = by[("us-gaap:RestructuringCharges", "2025-12-31", "2025-01-01", "")]
    assert zero.value == 0  # ixt:fixed-zero, shown as a dash
    eps = by[("us-gaap:EarningsPerShareDiluted", "2025-12-31", "2025-01-01", "")]
    assert (eps.value, eps.unit) == (7.17, "USD/shares")


def test_a_figure_repeated_in_the_filing_is_one_fact_with_its_row_label(tmp_path):
    facts, by = facts_by_concept(tmp_path)
    inventory = [f for f in facts if f.concept == "us-gaap:InventoryNet" and f.end == "2025-12-31"]
    assert len(inventory) == 1  # the table's and the prose's
    assert inventory[0].labels == ("Inventories",)
    fulfillment = by[("amzn:FulfillmentExpense", "2025-12-31", "2025-01-01", "")]
    assert fulfillment.labels == ("Fulfillment",)  # footnote marker dropped


def test_breakdowns_keep_their_dimension(tmp_path):
    _, by = facts_by_concept(tmp_path)
    dims = "us-gaap:StatementBusinessSegmentsAxis=amzn:AmazonWebServicesSegmentMember"
    aws = by[("us-gaap:Revenues", "2025-12-31", "2025-01-01", dims)]
    assert aws.value == 128_725_000_000
    assert readable_dims(aws.dims) == ("Statement Business Segments", "Amazon Web Services Segment")
    assert readable_dims("") == (None, None)


def test_words_split_concept_names():
    assert words("us-gaap:RevenueFromContractWithCustomer") == "Revenue From Contract With Customer"
    assert words("srt:ProductOrServiceAxis") == "Product Or Service"
    assert words("amzn:AWSMember") == "AWS"


def test_fiscal_periods_follow_the_filing_year_end():
    nvda = date(2025, 1, 26)  # NVIDIA's FY2025 ended in January 2025, after 52 weeks
    assert fiscal_period("2024-01-29", "2025-01-26", nvda, 2025) == (2025, "year")
    assert fiscal_period(None, "2024-01-28", nvda, 2025) == (2024, "year_end")
    assert fiscal_period("2023-01-30", "2024-01-28", nvda, 2025) == (2024, "year")
    assert fiscal_period("2024-10-28", "2025-01-26", nvda, 2025) == (None, None)  # a quarter
    assert fiscal_period(None, "2024-07-28", nvda, 2025) == (None, None)  # mid-year
    assert fiscal_period("2022-01-31", "2025-01-26", nvda, 2025) == (None, None)  # three years


def test_build_keeps_the_first_report_of_each_figure(facts_settings):
    conn = sqlite3.connect(facts_settings.facts_path)
    rows = dict(
        conn.execute(
            "SELECT fiscal_year, value FROM financials WHERE concept = 'us-gaap:InventoryNet'"
        ).fetchall()
    )
    assert rows == {2024: 34_000, 2025: 38_325}  # FY2024 as its own 10-K said, in millions
    units = {u for (u,) in conn.execute("SELECT DISTINCT unit FROM financials")}
    assert units == {"USD millions", "USD/shares"}
    quarters = conn.execute("SELECT count(*) FROM financials WHERE value = 213386").fetchone()
    assert quarters == (0,)  # not a full year


def test_build_writes_a_searchable_catalog(facts_settings):
    conn = sqlite3.connect(facts_settings.facts_path)
    text, years = conn.execute(
        "SELECT text, years FROM catalog WHERE concept = 'amzn:FulfillmentExpense'"
    ).fetchone()
    assert text == "Amazon | Fulfillment | Fulfillment Expense"
    assert years == "2024,2025"
