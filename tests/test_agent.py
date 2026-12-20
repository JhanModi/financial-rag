import pytest

from filings_rag.agent import TOOLS, Agent, load_answerer, unchecked_figures
from filings_rag.facts import FactsDB
from filings_rag.llm import LLMError, ToolCall, Turn, Usage
from filings_rag.pipeline import PipelineResult
from filings_rag.schema import Answer, Chunk, RetrievedChunk

INVENTORY_SQL = (
    "SELECT fiscal_year, value FROM financials WHERE concept = 'us-gaap:InventoryNet'"
    " ORDER BY fiscal_year"
)
CHANGE_SQL = """SELECT (SELECT value FROM financials WHERE concept = 'us-gaap:InventoryNet'
    AND fiscal_year = 2025) - (SELECT value FROM financials WHERE concept = 'us-gaap:InventoryNet'
    AND fiscal_year = 2024) AS change"""


def call(name, **arguments):
    return ToolCall(id=f"id-{name}-{len(arguments)}", name=name, arguments=arguments)


def turn(*calls, text=""):
    return Turn(text=text, calls=list(calls), usage=Usage(100, 10, 5.0, "fake"))


class FakeLLM:
    """Replays scripted turns, and keeps each transcript it was sent."""

    def __init__(self, *turns):
        self.turns = list(turns)
        self.transcripts = []

    def chat(self, system, transcript, tools):
        assert [tool["name"] for tool in tools] == [tool["name"] for tool in TOOLS]
        self.transcripts.append(list(transcript))
        reply = self.turns.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeRag:
    def __init__(self):
        self.retriever = None
        self.questions = []

    def run(self, question):
        self.questions.append(question)
        chunk = Chunk("AMZN_2025_00001", "AMZN", 2025, "We had about 1.5 million employees.")
        answer = Answer("About 1.5 million [1].", ["AMZN_2025_00001"], input_tokens=2000,
                        output_tokens=50)  # fmt: skip
        return PipelineResult(question, [RetrievedChunk(chunk, 1.0)], answer, 300.0, 700.0)


@pytest.fixture
def make_agent(facts_settings):
    def make(*turns):
        llm, rag = FakeLLM(*turns), FakeRag()
        agent = Agent(facts_settings, llm=llm, rag=rag, facts=FactsDB(facts_settings.facts_path))
        return agent, llm, rag

    return make


def test_search_filings_first_routes_the_question_to_rag(make_agent):
    agent, llm, rag = make_agent(turn(call("search_filings")))
    result = agent.run("How many people work at Amazon?")
    assert result.route == "filing_text"
    assert rag.questions == ["How many people work at Amazon?"]
    assert result.answer.text == "About 1.5 million [1]."
    assert len(result.retrieved) == 1
    assert (result.answer.input_tokens, result.answer.output_tokens) == (2100, 60)


def test_figures_come_from_the_facts(make_agent):
    agent, llm, rag = make_agent(
        turn(call("run_sql", query=INVENTORY_SQL)),
        turn(
            call(
                "answer", text="Inventories were $38,325 million at FY2025 year end.", refused=False
            )
        ),  # fmt: skip
    )
    result = agent.run("How much inventory did Amazon hold at the end of 2025?")
    assert result.route == "financial_data"
    assert result.answer.text.startswith("Inventories were $38,325 million")
    assert result.answer.unchecked_figures == []
    assert result.retrieved == [] and rag.questions == []
    assert [step["tool"] for step in result.steps] == ["run_sql", "answer"]
    assert result.steps[0]["result"]["rows"] == [[2024, 34000], [2025, 38325]]
    # The question went out with find_metrics' candidates for the company it names.
    first = llm.transcripts[0][0]["content"]
    assert "Candidates from find_metrics" in first and "us-gaap:InventoryNet" in first
    # The query result went back to the model as the reply to its tool call.
    tool_reply = llm.transcripts[1][-1]
    assert tool_reply["role"] == "tool" and tool_reply["call"].name == "run_sql"


def test_a_figure_no_query_returned_is_sent_back_once(make_agent):
    agent, llm, rag = make_agent(
        turn(call("run_sql", query=INVENTORY_SQL)),
        turn(call("answer", text="Inventory rose by $4,300 million.", refused=False)),
        turn(call("run_sql", query=CHANGE_SQL)),
        turn(call("answer", text="Inventory rose by $4,325 million.", refused=False)),
    )
    result = agent.run("How much did Amazon's inventory grow in 2025?")
    assert result.answer.text == "Inventory rose by $4,325 million."
    assert result.answer.unchecked_figures == []
    feedback = llm.transcripts[2][-1]["content"]
    assert "$4,300 million" in feedback and "Compute them in SQL" in feedback


def test_a_second_unchecked_answer_is_kept_but_flagged(make_agent):
    wrong = turn(call("answer", text="Inventory rose by $4,300 million.", refused=False))
    agent, _, _ = make_agent(turn(call("run_sql", query=INVENTORY_SQL)), wrong, wrong)
    result = agent.run("How much did Amazon's inventory grow in 2025?")
    assert result.route == "financial_data"
    assert result.answer.unchecked_figures == ["$4,300 million"]


def test_a_refusal_from_the_data_falls_back_to_rag(make_agent):
    agent, _, rag = make_agent(
        turn(call("find_metrics", search="Prime members", ticker="AMZN")),
        turn(call("answer", text="The data has no Prime member count.", refused=True)),
    )
    result = agent.run("How many Prime members did Amazon have?")
    assert result.route == "fallback"
    assert rag.questions == ["How many Prime members did Amazon have?"]
    assert result.steps[0]["tool"] == "find_metrics"


def test_a_repeated_tool_call_is_not_run_again(make_agent):
    sql = call("run_sql", query=INVENTORY_SQL)
    agent, llm, _ = make_agent(
        turn(sql),
        turn(sql),
        turn(call("answer", text="Inventories were $38,325 million.", refused=False)),
    )
    result = agent.run("Amazon inventory in 2025?")
    assert "already ran this" in result.steps[1]["result"]["error"]
    assert result.route == "financial_data"


def test_bad_sql_goes_back_to_the_model_as_an_error(make_agent):
    agent, llm, _ = make_agent(
        turn(call("run_sql", query="DELETE FROM facts")),
        turn(call("answer", text="Can't tell.", refused=True)),
    )
    result = agent.run("Delete everything")
    assert result.steps[0]["result"] == {"error": "Only SELECT queries can run."}
    assert result.route == "fallback"


def test_a_plain_text_reply_counts_as_the_answer(make_agent):
    agent, _, _ = make_agent(
        turn(call("run_sql", query=INVENTORY_SQL)),
        turn(text="Inventories were $38,325 million."),
    )
    result = agent.run("Amazon inventory in 2025?")
    assert result.route == "financial_data"
    assert result.answer.text == "Inventories were $38,325 million."


def test_model_errors_are_raised(make_agent):
    agent, _, rag = make_agent(LLMError("rate limited"))
    with pytest.raises(LLMError, match="rate limited"):
        agent.run("Amazon inventory in 2025?")
    assert rag.questions == []


def test_an_endless_loop_falls_back_to_rag(make_agent):
    loop = [turn(call("find_metrics", search=f"try {n}")) for n in range(6)]
    agent, _, rag = make_agent(*loop)
    result = agent.run("Amazon inventory in 2025?")
    assert result.route == "fallback" and len(rag.questions) == 1


@pytest.mark.parametrize(
    ("text", "flagged"),
    [
        ("Revenue was $34,550 million.", []),
        ("Revenue was $34.55 billion, or about $34.6 billion.", []),
        ("Revenue was 34,550.", []),
        ("Revenue rose 9.1% in fiscal 2025.", []),
        ("Apple spent $2,062 million more.", ["$2,062 million"]),
        ("Margins were 45%.", ["45%"]),
        ("In FY2025 and 2024, across 3 segments.", []),  # years, small counts
        ("It held $5 billion of $50,000 million.", ["$5 billion"]),
    ],
)
def test_unchecked_figures(text, flagged):
    results = [{"rows": [["AAPL", 2025, 34550], ["MSFT", 2025, 32488], [None, 0.0911, 50000]]}]
    assert unchecked_figures(text, results) == flagged


def test_numbers_from_the_question_are_not_checked():
    assert unchecked_figures("Above $100 million: yes.", [], "Was it above $100 million?") == []


def test_the_answerer_comes_from_config(facts_settings):
    from dataclasses import replace

    with pytest.raises(ValueError, match="answerer"):
        load_answerer(replace(facts_settings, answerer="oracle"))
