"""The web app's look: its page sections as HTML, and an answer rendered for display.

No Streamlit here, so it can be tested on its own; streamlit_app.py puts the pieces on the page.
Anything from a filing or the answer model is escaped before it goes into HTML.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import quote

CSS_PATH = Path(__file__).with_name("ui.css")
REPO_URL = "https://github.com/JhanModi/financial-rag"

# Figures from the README's results, as of the last eval. Update them with it.
PASSAGES = 3_211
TYPE_ACCURACY = [("Facts", 16, 16), ("Tables", 11, 19), ("Comparisons", 7, 14)]
DEV_PATH = [  # accuracy by hand on the 32 answerable dev questions, one change per run
    ("Baseline", 22),
    ("Structured parser", 19),
    ("Section chunks", 19),
    ("Hybrid search", 28),
    ("Reranker", 50),
    ("Per-company search", 56),
    ("Spelled-out abbreviations", 59),
]

_CITE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")  # [2] or [1, 3], as generation.py reads them
_BOLD = re.compile(r"\*\*(.+?)\*\*")
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s+")


@dataclass(frozen=True)
class Excerpt:
    number: int  # as the model saw it: [1] is the first excerpt
    source: str
    text: str
    cited: bool


def css() -> str:
    return f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>"


def answer_html(text: str) -> str:
    """The model's reply as HTML: paragraphs, bullet lists, **bold**, and [n] markers as
    citation chips. Everything else is escaped, so a reply can't add markup, and "$" stays a
    dollar sign (st.markdown would read two of them as a formula)."""
    blocks: list[str] = []
    items: list[str] = []

    def end_list() -> None:
        if items:
            blocks.append("<ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>")
            items.clear()

    for line in text.strip().splitlines():
        if not line.strip():
            end_list()
        elif _BULLET.match(line):
            items.append(_inline(_BULLET.sub("", line, count=1)))
        else:
            end_list()
            blocks.append(f"<p>{_inline(line.strip())}</p>")
    end_list()
    return "".join(blocks)


def _inline(text: str) -> str:
    out = _BOLD.sub(r"<strong>\1</strong>", html.escape(text, quote=False))
    return _CITE.sub(lambda m: "".join(_chip(n.strip()) for n in m.group(1).split(",")), out)


def _chip(number: int | str) -> str:
    return f'<span class="cite">{number}</span>'


def result_html(
    question: str,
    answer: str,
    refused: bool,
    excerpts: list[Excerpt],
    *,
    passages: int,
    model: str,
    retrieval_s: float,
    generation_s: float,
    tokens_in: int,
    tokens_out: int,
    dropped: int = 0,
) -> str:
    """The console's output for one question: what each step did, the answer, its sources."""
    cited = [e for e in excerpts if e.cited]
    steps = [
        ("ok", f"Searched {passages:,} passages by meaning and keywords, kept the best "
               f"{len(excerpts)}", f"{retrieval_s:.1f} s"),
        ("ok", f"Answered with {model} ({tokens_in:,} tokens in, {tokens_out:,} out)",
         f"{generation_s:.1f} s"),
    ]  # fmt: skip
    if refused:
        steps.append(("info", "Not in the excerpts: said so instead of guessing", ""))
    else:
        noun = "citation" if len(cited) == 1 else "citations"
        steps.append(("ok", f"{len(cited)} {noun} checked against the excerpts", ""))
    if dropped:
        steps.append(("warn", f"Dropped {dropped} citation(s) to excerpts that don't exist", ""))
    trace = "".join(
        f'<div class="ln {kind}"><span>{html.escape(text)}</span><span class="t">{t}</span></div>'
        for kind, text, t in steps
    )
    label = "Not in the filings" if refused else "Answer"
    card = (
        f'<div class="answer{" refused" if refused else ""}">'
        f'<div class="answer-k">{label}</div>{answer_html(answer)}</div>'
    )
    return (
        f'<div class="term-out"><div class="ln q">&rsaquo; {html.escape(question)}</div>'
        f"{trace}</div>{card}{sources_html(excerpts)}"
    )


def sources_html(excerpts: list[Excerpt]) -> str:
    cited = [e for e in excerpts if e.cited]
    out = ""
    if cited:
        rows = "".join(
            f'<div class="source">{_chip(e.number)}<span>{html.escape(e.source)}</span></div>'
            for e in cited
        )
        out += f'<div class="sources"><div class="k">Sources</div>{rows}</div>'
    rows = "".join(
        f'<details class="excerpt{" cited" if e.cited else ""}"><summary>{_chip(e.number)}'
        f"<span>{html.escape(e.source)}</span>"
        f"{'<em>cited</em>' if e.cited else ''}</summary><pre>{html.escape(e.text)}</pre></details>"
        for e in excerpts
    )
    noun = "excerpt" if len(excerpts) == 1 else "excerpts"
    return out + (
        f'<div class="excerpts"><div class="k">All {len(excerpts)} {noun} the model was given'
        f"</div>{rows}</div>"
    )


def notice_html(text: str, kind: str = "warn") -> str:
    return f'<div class="notice {kind}">{html.escape(text)}</div>'


def idle_html(passages: int = PASSAGES) -> str:
    return (
        '<div class="term-out">'
        f'<div class="ln ok"><span>Ready: 10 filings, {passages:,} passages indexed</span></div>'
        '<div class="ln dim"><span>Pick an example or type a question'
        '<span class="cursor"></span></span></div></div>'
    )


def console_head(model: str) -> str:
    return (
        '<div class="term-bar"><span>filings-rag / ask</span>'
        '<span class="status"><span class="live"></span>Online</span></div>'
        '<div class="term-head"><b>Ask the 10-Ks</b>'
        f'<span class="mono">{html.escape(model)}</span></div>'
    )


def console_foot(left: int, per_day: int) -> str:
    return (
        f'<div class="term-foot">{left} of {per_day} questions left today, across all visitors. '
        "Answers can be wrong: check the cited excerpts.</div>"
    )


def top() -> str:
    return f"""
<nav class="topnav"><div class="wrap nav-in">
  <a class="brand" href="#top">{_BRAND_MARK}Filings&nbsp;RAG</a>
  <div class="nav-links"><a href="#ask">Ask</a><a href="#evidence">Evidence trail</a>
    <a href="#results">Results</a><a href="#how">How it works</a></div>
  <a class="btn outline" href="{REPO_URL}" target="_blank" rel="noopener">View on GitHub</a>
</div></nav>
<section class="hero" id="top">{_hero_art()}<div class="wrap">
  <div class="eyebrow"><span>Retrieval-augmented answers from <b>SEC 10-K filings</b></span></div>
  <h1><span class="l1">Ten annual reports.</span>
    <span class="l2"><span class="arrow">&rarr;</span>
      <span class="green">One cited answer.</span></span>
    <span class="l3"><span class="arrow">&rarr;</span>
      Or an honest &ldquo;not there.&rdquo;</span></h1>
  <p class="lede">Ask about the FY2024 and FY2025 annual reports of five companies. Every figure
    links to the passage it came from, and when the filings don't hold the answer, it says so
    instead of guessing.</p>
  <a class="btn green big" href="#ask">Ask the filings</a>
</div></section>
<div id="ask" class="anchor"></div>"""


def coverage(companies: dict[str, str], years: list[int]) -> str:
    chips = "".join(
        f'<span class="co"><b>{html.escape(t)}</b>{html.escape(n)}</span>'
        for t, n in companies.items()
    )
    span = f"FY{min(years)} and FY{max(years)}" if years else ""
    return f"""
<section class="coverage"><div class="wrap">
  <div class="k">Covers</div>
  <div class="cos">{chips}</div>
  <div class="note">{span} 10-K filings &middot; {PASSAGES:,} passages &middot;
    47,000 to 86,000 words per filing</div>
</div></section>"""


def evidence() -> str:
    return f"""
<section class="band" id="evidence"><div class="wrap">
  <div class="tag">Evidence trail</div>
  <h2>Every answer shows its work.</h2>
  <p class="sub">The model sees only the excerpts the search found, five per company, and only
    citations that point at one of them survive. <b>No excerpt, no figure.</b></p>
  <div class="cols">
    <div class="features">
      <div class="feature reveal"><h3>Cited, then checked in code</h3><p>The model returns its
        answer and the excerpt numbers it used as structured JSON. A citation to an excerpt it
        wasn't given is dropped before you see it.</p></div>
      <div class="feature on reveal"><h3>Refuses instead of guessing</h3><p>Ask about a company,
        a year or a figure the filings don't cover, and it says so. It refused all 15 such
        questions in the eval.</p></div>
      <div class="feature reveal"><h3>Two searches, one ranking</h3><p>A meaning-based search
        and a keyword search each bring 50 candidates. They're fused by rank, then a
        cross-encoder rereads the top 20 and keeps 5.</p></div>
      <div class="gate reveal">
        <div class="gate-k">{_SHIELD}Refusal gate</div>
        <p><b>What if the filings don't say?</b> The reply is marked as a refusal, and the app
          shows it as one rather than as an answer.</p>
        <div class="gate-row"><div><b>&ldquo;What was Tesla's revenue in 2024?&rdquo;</b>
          <small>Not one of the five companies</small></div><span class="badge">Refused</span></div>
        <div class="gate-row on"><div><b>&ldquo;What was Microsoft's revenue in FY2025?&rdquo;</b>
          <small>Evidence: 2 cited excerpts</small></div>
          <span class="badge green">Answered</span></div>
      </div>
    </div>
    <div class="trail">
      <div class="node reveal"><div class="k">Your question</div>
        <div class="v">&ldquo;What was Microsoft's total revenue in fiscal 2025?&rdquo;</div></div>
      <div class="link"></div>
      <div class="node reveal"><div class="k">Hybrid search</div>
        <div class="v">Meaning top 50 &middot; keyword (BM25) top 50 &middot;
          fused by rank</div></div>
      <div class="link"></div>
      <div class="node reveal"><div class="k">Rerank</div>
        <div class="v">A cross-encoder rereads 20 candidates &middot; keeps 5</div></div>
      <div class="link"></div>
      <div class="node reveal"><div class="k">Answer</div>
        <div class="v">&ldquo;$281,724 million&rdquo; {_chip(4)}{_chip(5)}</div></div>
      <div class="link"></div>
      <div class="node final reveal"><div class="k">Citation check</div>
        <div class="v">Both citations are real excerpts &middot;
          shown with their filing and Item</div></div>
      <p class="caption">An answer from the live app. The eval logs every step, per question.</p>
    </div>
  </div>
</div></section>"""


def results(per_day: int) -> str:
    meters = "".join(
        f'<div class="meter" title="{name}: {right} of {total} right">'
        f'<span class="name">{name}</span><span class="track">'
        f'<span class="fill" style="width:{100 * right / total:.0f}%"></span></span>'
        f'<span class="fig">{right}/{total}</span></div>'
        for name, right, total in TYPE_ACCURACY
    )
    bars = "".join(  # on a 0-100% track, so a bar's length is its accuracy
        f'<div class="bar{" on" if i == len(DEV_PATH) - 1 else ""}" title="{name}: {score}%">'
        f'<span class="name">{name}</span><span class="track">'
        f'<span class="fill" style="width:{score}%"></span></span>'
        f'<span class="fig">{score}%</span></div>'
        for i, (name, score) in enumerate(DEV_PATH)
    )
    stats = "".join(
        f'<div class="stat reveal"><div class="big">{big}</div><div class="what">{what}</div>'
        f'<div class="how">{how}</div></div>'
        for big, what, how in (
            ("69%", "Answered correctly", "34 of 49 answerable questions, graded by hand"),
            ("100%", "Correct refusals", "all 15 questions the filings can't answer"),
            ("88%", "On the held-out set", "15 of 17, scored once, after tuning stopped"),
            ("2&ndash;3 s", "Per question", "search on a CPU, answer from a hosted model"),
        )
    )
    return f"""
<section class="band alt" id="results"><div class="wrap">
  <div class="tag">Results</div>
  <h2>Measured, not vibes.</h2>
  <p class="sub">64 hand-written questions, each with the exact passage that answers it,
    <b>graded by hand</b>. 23 were held out and scored once, at the end.</p>
  <div class="stats">{stats}</div>
  <div class="cols charts">
    <div class="card reveal"><div class="card-h"><b>Right, by question type</b>
      <span class="badge green">All 49</span></div>{meters}
      <p class="card-note">Tables and comparisons miss when the right row ranks just outside
        the five excerpts.</p></div>
    <div class="card reveal"><div class="card-h"><b>Dev accuracy, one change at a time</b>
      <span class="badge">32 questions</span></div>{bars}</div>
  </div>
  <div class="dark-card reveal">
    <div><h3>Built on a $0 budget.</h3><p>Local embeddings (bge-small), a tiny reranker on the
      CPU, a keyword index written from scratch, and open-weight answer models:
      <b>gpt-oss-20b</b> on Groq's free plan for this app, qwen3.5:4b on a laptop GPU while
      building it. Rate limits keep it free: {per_day} questions a day across all visitors.</p>
    </div>
    <div class="cost"><div class="k">Running cost</div><div class="big">$0</div>
      <div class="g">Free tiers only</div></div>
  </div>
</div></section>"""


def how() -> str:
    steps = [
        ("Parse", "Downloads each 10-K from SEC EDGAR and turns its HTML into text, keeping "
                  "tables as labelled rows."),
        ("Chunk", f"Splits by 10-K Item into chunks of about 1,500 characters, whole sentences "
                  f"and table rows: {PASSAGES:,} in all."),
        ("Index", "Embeds each chunk with bge-small into a local Qdrant index, beside a BM25 "
                  "keyword index."),
        ("Search", "Runs both searches and fuses them by rank. A question naming two companies "
                   "gets one search per company."),
        ("Rerank", "A small cross-encoder rereads the top 20 candidates and keeps the best 5."),
        ("Answer", "The model answers from those excerpts only, as JSON with its citations, "
                   "which are checked in code."),
    ]  # fmt: skip
    chips = '<span class="sep">&rarr;</span>'.join(
        f'<span class="chip{" on" if i == len(steps) - 1 else ""}">{name}</span>'
        for i, (name, _) in enumerate(steps)
    )
    cards = "".join(
        f'<div class="step reveal"><div class="n">Step {i}</div><h3>{name}</h3><p>{text}</p></div>'
        for i, (name, text) in enumerate(steps, start=1)
    )
    return f"""
<section class="band" id="how"><div class="wrap">
  <h2 class="center">How it works</h2>
  <p class="sub center">Six steps from filing to answer.</p>
  <div class="chips">{chips}</div>
  <div class="steps">{cards}</div>
</div></section>"""


def closing(model: str, left: int, per_day: int) -> str:
    return f"""
<section class="cta"><div class="wrap center">
  <h2>Ask the filings.</h2>
  <p class="lede">Free to try: {left} of {per_day} questions left today.</p>
  <a class="btn green big" href="#ask">Ask a question &rarr;</a>
  <p class="fine">Every answer cites its excerpts. Check them: answers can be wrong, and
    nothing here is investment advice.</p>
  <div class="checks"><span>&#10003; 64-question eval set</span><span>&#10003; Graded by hand</span>
    <span>&#10003; Holdout scored once</span></div>
</div>
<footer class="wrap foot"><span class="brand">{_BRAND_MARK}Filings&nbsp;RAG</span>
  <span>Answers from <code>{html.escape(model)}</code> &middot;
    <a href="{REPO_URL}" target="_blank" rel="noopener">Code and case study on GitHub</a></span>
</footer></section>
<div class="floatnav"><a href="#ask">Ask</a><a href="#evidence">Evidence</a>
  <a href="#results">Results</a><a href="#how">How it works</a>
  <a class="go" href="{REPO_URL}" target="_blank" rel="noopener">GitHub</a></div>"""


_BRAND_MARK = '<span class="mark"><i></i><i></i><i></i></span>'

# The hero's backdrop: three faint price-like lines (a seeded random walk). Decoration, not data.
_MAIN_Y = (242, 229, 245, 213, 228, 214, 195, 208, 182, 193, 171, 166, 175, 186, 149, 148,
           160, 168, 145, 131, 151, 104, 134, 103, 90, 83, 86, 102, 68, 80, 76)  # fmt: skip
_SIDE_Y = (
    (214, 215, 223, 208, 207, 207, 193, 200, 201, 204, 182, 186, 178, 196, 190, 170,
     194, 191, 180, 177, 162, 156, 168, 153, 154, 154, 146, 155, 153, 162, 151),
    (283, 282, 280, 262, 271, 266, 267, 257, 257, 260, 254, 258, 247, 247, 258, 251,
     251, 254, 245, 238, 251, 245, 245, 243, 248, 235, 241, 232, 234, 235, 226),
)  # fmt: skip


def _line(ys: tuple[int, ...], width: int = 1200) -> str:
    step = width // (len(ys) - 1)
    return "M" + " L".join(f"{i * step} {y}" for i, y in enumerate(ys))


def _svg_url(svg: str) -> str:
    """st.html strips inline <svg>, so pictures go in as CSS data URLs instead."""
    return "url('data:image/svg+xml," + quote(svg, safe="") + "')"


_SVG = "<svg xmlns='http://www.w3.org/2000/svg' "
_SIDE = "stroke='#64748b' stroke-opacity='.35' stroke-width='1.25'"  # slate-500


def _hero_art() -> str:
    main = _line(_MAIN_Y)
    side_a, side_b = (_line(ys) for ys in _SIDE_Y)
    dots = "".join(f"<circle cx='{i * 40}' cy='{_MAIN_Y[i]}' r='3.5'/>" for i in (8, 16, 24))
    svg = (
        f"{_SVG}viewBox='0 0 1200 320' preserveAspectRatio='xMidYMax slice'>"
        "<defs><linearGradient id='f' x1='0' y1='0' x2='0' y2='1'>"
        "<stop offset='0' stop-color='#10b981' stop-opacity='.16'/>"
        "<stop offset='1' stop-color='#10b981' stop-opacity='0'/></linearGradient></defs>"
        f"<path d='{main} L1200 320 L0 320 Z' fill='url(#f)'/>"
        "<g fill='none' stroke-linejoin='round' stroke-linecap='round'>"
        f"<path d='{side_a}' {_SIDE}/><path d='{side_b}' {_SIDE} stroke-dasharray='3 7'/>"
        f"<path d='{main}' stroke='#34d399' stroke-opacity='.5' stroke-width='1.6'/></g>"
        f"<g fill='#0f172a' stroke='#34d399' stroke-opacity='.7' stroke-width='1.5'>{dots}</g>"
        "</svg>"
    )
    style = f"background-image:{_svg_url(svg)}"
    return f'<div class="hero-art" aria-hidden="true" style="{style}"></div>'


_SHIELD = '<span class="ico" aria-hidden="true" style="--ico:{}"></span>'.format(
    _svg_url(
        f"{_SVG}viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' "
        "stroke-linecap='round' stroke-linejoin='round'>"
        "<path d='M12 3l8 3v6c0 4.5-3.4 8.3-8 9-4.6-.7-8-4.5-8-9V6l8-3z'/><path d='M9 12l2 2 4-4'/>"
        "</svg>"
    )
)
