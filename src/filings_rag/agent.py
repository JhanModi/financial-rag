"""A tool-using agent that routes each question: figures to SQL over the XBRL facts, the rest
to RAG.

The model's first tool call is the route. search_filings hands the question to the RAG pipeline,
unchanged. find_metrics and run_sql answer it from the facts: arithmetic happens in SQL, and
before an answer is accepted, code checks that every figure in it appears in a query result. An
answer with a figure that doesn't gets one more turn to compute it in SQL; after that the figure
is flagged. If the facts don't answer the question, RAG gets it after all.

Routing by tool choice costs no extra model call: a narrative question takes two (the choice,
then RAG's answer), a figure question two or three.
"""

from __future__ import annotations

import json
import re
import time

from filings_rag.config import Settings, get_settings
from filings_rag.facts import VIEW_SCHEMA, FactsDB, QueryError
from filings_rag.generation import COMPANIES
from filings_rag.llm import ToolCall, ToolLLM, Usage, load_llm
from filings_rag.pipeline import PipelineResult, RagPipeline
from filings_rag.retrieval import companies_in, spell_out
from filings_rag.schema import Answer

MAX_TURNS = 6  # model calls before the agent gives up and hands over to RAG
CANDIDATES = 5  # find_metrics results per company, shown with the question
DATA_TOOLS = ("find_metrics", "run_sql")

AGENT_PROMPT = f"""\
You answer questions about five companies' annual reports (10-K filings) for an analyst who \
needs answers they can check. You have two sources:

- The financial data tagged in the filings (XBRL), through find_metrics and run_sql. Use it for \
a figure from the financial statements or their notes: revenue (in total, or for a segment, \
product line or region), costs and expenses, income, assets such as inventory or goodwill, \
liabilities such as payables or debt, equity, cash flows, share counts, per-share amounts; and \
for how such figures changed between years or compare between companies.
- The filings' text, through search_filings. Use it for anything else: employees, products, \
customers, risks, strategy, legal matters, events, or why something happened. It hands the \
question over and ends your turn.

The data is one SQLite view:
{VIEW_SCHEMA}
- Companies: Apple (AAPL), Microsoft (MSFT), NVIDIA (NVDA), Amazon (AMZN), Alphabet (GOOGL). \
No others.
- fiscal_year is the calendar year the company's fiscal year ends in: NVIDIA's fiscal 2025 \
ended in January 2025. Years run from about 2022 to 2025.
- period is 'year' for amounts over a fiscal year (revenue, expenses, cash flows) and \
'year_end' for balances on its last day (inventory, goodwill, payables).
- concept is the XBRL tag, such as 'us-gaap:InventoryNet'. label is the line item's wording in \
the filing; one figure can carry several, joined by ' / '.
- segment is NULL for a company-wide figure. A breakdown row has breakdown (the axis, such as \
'Statement Business Segments' or 'Product Or Service') and segment (the member, such as \
'Google Cloud') set. Filter on segment IS NULL unless the question asks about part of the \
company.
- value is in the row's unit: 'USD millions' for dollar amounts (31370 means $31,370 million), \
'shares', 'USD/shares' for per-share amounts, 'pure' for ratios.
- Each figure is as first reported, in that fiscal year's own 10-K.

How to work with the data:
1. Pick the concept from the candidates given with the question, or call find_metrics with \
other words if none fits.
2. Call run_sql to get the figures. Do any arithmetic (differences, totals, ratios, percent \
changes) in the SQL, so every number you report comes from a query result. Select concept, \
fiscal_year and segment along with the values, to check each row is the one you meant.
3. Call answer: one to three sentences, with dollar figures in millions as in "$31,370 \
million". Say what each figure is and its fiscal year. Use only figures from your query results.
4. If the data doesn't have the company, the fiscal year or the figure the question asks \
about, call answer with refused set to true and say in one sentence what's missing. Never \
substitute another year, company or figure.
"""

TOOLS = [
    {
        "name": "find_metrics",
        "description": "Search the figures each company reports, by their wording and meaning."
        " Returns concepts with their filing label, segment, unit and fiscal years.",
        "parameters": {
            "type": "object",
            "properties": {
                "search": {
                    "type": "string",
                    "description": "The figure in words, e.g. 'inventory' or 'AWS net sales'",
                },
                "ticker": {"type": "string", "enum": list(COMPANIES)},
            },
            "required": ["search"],
        },
    },
    {
        "name": "run_sql",
        "description": "Run one read-only SQLite SELECT on the financials view. Returns at most"
        " 30 rows.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "search_filings",
        "description": "Hand the question to a search of the filings' text, which answers it"
        " from the passages it finds. For anything that isn't a reported figure.",
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "answer",
        "description": "Give the final answer to the question, from your query results.",
        "parameters": {
            "type": "object",
            "properties": {"text": {"type": "string"}, "refused": {"type": "boolean"}},
            "required": ["text", "refused"],
        },
    },
]


class Agent:
    """The same interface as RagPipeline: run(question) -> PipelineResult."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: ToolLLM | None = None,
        rag: RagPipeline | None = None,
        facts: FactsDB | None = None,
    ):
        self.settings = settings or get_settings()
        self.rag = rag or RagPipeline(self.settings)
        self.retriever = self.rag.retriever
        self.llm = llm or load_llm(self.settings)
        self.facts = facts or FactsDB(
            self.settings.facts_path,
            self.settings.facts_vectors_path,
            getattr(self.retriever, "embedder", None),
        )

    def run(self, question: str) -> PipelineResult:
        start = time.perf_counter()
        answer, steps, usages, tool_ms = self.answer_from_facts(question)
        if answer is not None and not answer.refused:
            return _result(question, [], answer, usages, start, tool_ms, "financial_data", steps)
        # Handed over at once: routed to the text. Otherwise the data didn't answer it.
        used_data = any(step["tool"] in DATA_TOOLS for step in steps)
        route = "filing_text" if answer is None and not used_data else "fallback"
        rag = self.rag.run(question)
        return _result(
            question, rag.retrieved, rag.answer, usages, start, tool_ms + rag.retrieval_ms,
            route, steps, rag_tokens=(rag.answer.input_tokens, rag.answer.output_tokens),
        )  # fmt: skip

    def answer_from_facts(
        self, question: str
    ) -> tuple[Answer | None, list[dict], list[Usage], float]:
        """The tool loop. Returns the answer (None if the model called search_filings, refused
        if the data didn't answer it), the steps taken, each model call's usage, and the time
        spent in the tools."""
        transcript: list[dict] = [{"role": "user", "content": self._first_message(question)}]
        steps: list[dict] = []
        usages: list[Usage] = []
        results: list[dict] = []  # every query result, for the figure check
        seen: set[str] = set()  # tool calls already run, to stop a model that repeats one
        tool_ms, retried = 0.0, False
        for _ in range(MAX_TURNS):
            # A model error (a rate limit, say) is raised, not answered around: RAG calls the
            # same model, and in an eval the row should show the error, to be run again.
            turn = self.llm.chat(AGENT_PROMPT, transcript, TOOLS)
            usages.append(turn.usage)
            calls = turn.calls or [  # a reply without a tool call is the answer
                ToolCall("text", "answer", {"text": turn.text, "refused": False})
            ]
            transcript.append({"role": "assistant", "content": turn.text, "calls": turn.calls})
            for call in calls:
                if call.name == "search_filings":
                    steps.append({"tool": call.name, "arguments": {}, "result": "handed over"})
                    return None, steps, usages, tool_ms
                if call.name == "answer":
                    text = str(call.arguments.get("text", "")).strip()
                    refused = bool(call.arguments.get("refused")) or not text
                    unchecked = [] if refused else unchecked_figures(text, results, question)
                    if unchecked and not retried:
                        retried = True
                        feedback = (
                            f"These figures aren't in any query result: {', '.join(unchecked)}."
                            " Compute them in SQL, e.g. SELECT (SELECT value FROM financials"
                            " WHERE ...) - (SELECT value FROM financials WHERE ...) AS"
                            " difference, then call answer again with the result."
                        )
                        steps.append({"tool": "answer", "arguments": call.arguments,
                                      "result": {"rejected": feedback}})  # fmt: skip
                        _reply(transcript, call, turn.calls, {"error": feedback})
                        continue
                    steps.append({"tool": "answer", "arguments": call.arguments, "result": "ok"})
                    answer = Answer(text=text, refused=refused, unchecked_figures=unchecked)
                    return answer, steps, usages, tool_ms
                key = json.dumps([call.name, call.arguments], sort_keys=True)
                if key in seen:
                    result = {"error": "You already ran this; its result is above. Use it, or"
                              " call answer."}  # fmt: skip
                else:
                    seen.add(key)
                    started = time.perf_counter()
                    result = self._run_tool(call)
                    tool_ms += (time.perf_counter() - started) * 1000
                if "rows" in result:
                    results.append(result)
                steps.append({"tool": call.name, "arguments": call.arguments, "result": result})
                _reply(transcript, call, turn.calls, result)
        missing = Answer(text="The financial data didn't answer this.", refused=True)
        return missing, steps, usages, tool_ms

    def _first_message(self, question: str) -> str:
        """The question, with find_metrics' best matches for each company it names."""
        tickers = companies_in(question) or [None]
        search = spell_out(question)
        found = []
        for ticker in tickers:
            found += self.facts.find(search, ticker, CANDIDATES if ticker else 2 * CANDIDATES)
        lines = "\n".join(json.dumps(metric.to_dict()) for metric in found)
        return f"Question: {question.strip()}\n\nCandidates from find_metrics:\n{lines}"

    def _run_tool(self, call: ToolCall) -> dict:
        args = call.arguments
        if call.name == "find_metrics":
            ticker = args.get("ticker") if args.get("ticker") in COMPANIES else None
            found = self.facts.find(str(args.get("search", "")), ticker)
            if not found:
                return {"metrics": [], "note": "Nothing matched. Try other words."}
            return {"metrics": [metric.to_dict() for metric in found]}
        if call.name == "run_sql":
            try:
                result = self.facts.query(str(args.get("query", "")))
            except QueryError as exc:
                return {"error": str(exc)}
            return result if result["rows"] else result | {"note": "No rows matched."}
        return {"error": f"There's no tool {call.name!r}. Use one of: "
                + ", ".join(tool["name"] for tool in TOOLS)}  # fmt: skip


def _reply(transcript: list[dict], call: ToolCall, calls: list[ToolCall], result: dict) -> None:
    """Send a tool's result back: as a tool message, or as a user message if the model
    answered in plain text (there's no tool call to reply to)."""
    content = json.dumps(result)
    if call in calls:
        transcript.append({"role": "tool", "call": call, "content": content})
    else:
        transcript.append({"role": "user", "content": content})


def _result(
    question, retrieved, answer, usages, start, retrieval_ms, route, steps, rag_tokens=(0, 0)
) -> PipelineResult:
    """A PipelineResult whose token counts cover every call: the tool loop's and RAG's."""
    answer.input_tokens = sum(u.input_tokens for u in usages) + rag_tokens[0]
    answer.output_tokens = sum(u.output_tokens for u in usages) + rag_tokens[1]
    total_ms = (time.perf_counter() - start) * 1000
    return PipelineResult(
        question=question,
        retrieved=retrieved,
        answer=answer,
        retrieval_ms=retrieval_ms,
        generation_ms=max(total_ms - retrieval_ms, 0.0),
        route=route,
        steps=steps,
    )


# A figure: "$31,370", "2.5%", "1.69 billion", "68,960". Not part of a word ("FY2025").
_FIGURE = re.compile(
    r"(?<![\w.])(?P<dollar>\$\s?)?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"(?:\s*(?P<pct>%|percent)|\s*(?P<scale>billion|million|thousand)\b)?",
    re.IGNORECASE,
)


def unchecked_figures(text: str, results: list[dict], question: str = "") -> list[str]:
    """The figures in an answer that no query result contains, at the precision shown.

    A result's value counts in dollars, thousands, millions or billions, and a fraction as a
    percentage, so "$34,550 million", "$34.55 billion" and "34,550" all match 34550000000.
    Years, small counts without a unit, and numbers from the question itself aren't checked.
    """
    values = [
        abs(float(cell))
        for result in results
        for row in result["rows"]
        for cell in row
        if isinstance(cell, int | float) and not isinstance(cell, bool)
    ]
    candidates = {c for v in values for c in (v, v / 1e3, v / 1e6, v / 1e9, v * 100)}
    flagged = []
    for match in _FIGURE.finditer(text):
        number = float(match["num"].replace(",", "") + (match["dec"] or ""))
        marked = match["dollar"] or match["pct"] or match["scale"]
        plain = not marked and "," not in match["num"] and not match["dec"]
        if (plain and 1900 <= number <= 2100) or (not marked and number < 100):
            continue
        figure = match.group(0).strip()
        if figure in question:
            continue
        decimals = len(match["dec"]) - 1 if match["dec"] else 0
        tolerance = 0.5 * 10**-decimals + 1e-9
        if not any(abs(number - c) <= tolerance for c in candidates):
            flagged.append(figure)
    return flagged


def load_answerer(settings: Settings):
    """The pipeline settings.answerer names: RagPipeline or Agent."""
    if settings.answerer == "agent":
        return Agent(settings)
    if settings.answerer == "rag":
        return RagPipeline(settings)
    raise ValueError(f"answerer must be 'rag' or 'agent', got {settings.answerer!r}")
