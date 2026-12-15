"""The web app: ask about five companies' 10-K filings, get an answer that cites its excerpts.

Run it locally (answers from Ollama unless .env says otherwise):
    uv run streamlit run streamlit_app.py

Deployed on Streamlit Community Cloud, its settings come from the app's secrets instead of
.env: LLM_PROVIDER, LLM_MODEL and LLM_API_KEY (see README, "Deploying").
"""

from __future__ import annotations

import logging
import os
import threading
import uuid

import streamlit as st


def use_secrets() -> None:
    """Copy the host's secrets into the environment, where config.py reads its settings."""
    try:
        secrets = dict(st.secrets)
    except FileNotFoundError:  # running locally without .streamlit/secrets.toml: .env is used
        return
    for key, value in secrets.items():
        if isinstance(value, str | int | float):
            os.environ.setdefault(key, str(value))


use_secrets()

from filings_rag import ui  # noqa: E402  (after the secrets are in place)
from filings_rag.config import Settings, get_settings  # noqa: E402
from filings_rag.generation import COMPANIES, source_label  # noqa: E402
from filings_rag.limits import RateLimiter  # noqa: E402
from filings_rag.llm import LLMError  # noqa: E402
from filings_rag.pipeline import PipelineResult, RagPipeline  # noqa: E402

log = logging.getLogger("filings_rag.app")

EXAMPLES = [
    "What was Microsoft's total revenue in fiscal 2025?",
    "How many full-time employees did Apple have at the end of fiscal 2025?",
    "What were Alphabet's total revenues in 2024?",
    "What were NVIDIA's main risk factors in fiscal 2025?",
]


@st.cache_resource(
    show_spinner="Loading the search index and models. The first visit takes a minute."
)
def load_pipeline() -> tuple[RagPipeline, threading.Lock]:
    # One pipeline for every visitor, and one question at a time: the local index and the
    # models aren't built for concurrent calls, and the daily cap keeps the queue short.
    return RagPipeline(get_settings()), threading.Lock()


@st.cache_resource
def load_limiter() -> RateLimiter:
    settings = get_settings()
    return RateLimiter(settings.app_questions_per_day, settings.app_questions_per_visitor_hour)


def show(question: str, result: PipelineResult, passages: int, model: str) -> None:
    answer = result.answer
    cited = set(answer.cited_chunk_ids)
    excerpts = [
        ui.Excerpt(n, source_label(r.chunk), r.chunk.text, r.chunk.id in cited)
        for n, r in enumerate(result.retrieved, start=1)
    ]
    st.html(
        ui.result_html(
            question,
            answer.text,
            answer.refused,
            excerpts,
            passages=passages,
            model=model,
            retrieval_s=result.retrieval_ms / 1000,
            generation_s=result.generation_ms / 1000,
            tokens_in=answer.input_tokens,
            tokens_out=answer.output_tokens,
            dropped=len(answer.dropped_citations),
        )
    )


def ask(question: str, settings: Settings, limiter: RateLimiter) -> None:
    """Answer one question inside the console, or say why not."""
    refusal = limiter.acquire(st.session_state.visitor)
    if refusal:
        st.html(ui.notice_html(refusal))
        return
    pipeline, lock = load_pipeline()
    with st.spinner("Searching the filings and writing the answer..."), lock:
        try:
            result = pipeline.run(question)
        except LLMError as exc:
            st.html(ui.notice_html(f"The answer model failed: {exc}", "error"))
            return
        except Exception:
            log.exception("question failed")
            st.html(ui.notice_html("Something went wrong. Please try again later.", "error"))
            return
    passages = len(pipeline.retriever.chunks) or ui.PASSAGES
    show(question, result, passages, settings.llm_model)


def main() -> None:
    st.set_page_config(
        page_title="Filings RAG: ask the 10-Ks", page_icon=":page_facing_up:", layout="wide"
    )
    settings = get_settings()
    limiter = load_limiter()
    if "visitor" not in st.session_state:
        st.session_state.visitor = uuid.uuid4().hex

    st.html(ui.css())
    st.html(ui.top())
    with st.container(key="console"):
        st.html(ui.console_head(settings.llm_model))
        example = st.pills("Examples", EXAMPLES, label_visibility="collapsed")
        with st.form("ask", border=False):
            question = st.text_area(
                "Question",
                value=example or "",
                max_chars=settings.app_max_question_chars,
                placeholder="e.g. What were Alphabet's capital expenditures in 2024?",
                label_visibility="collapsed",
            )
            asked = st.form_submit_button("Ask", type="primary")
        if asked and question.strip():
            ask(question.strip(), settings, limiter)
        else:
            st.html(ui.idle_html())
        per_day = settings.app_questions_per_day
        st.html(ui.console_foot(limiter.left_today(), per_day))

    companies = {t: COMPANIES.get(t, t) for t in settings.tickers}
    st.html(ui.coverage(companies, list(settings.years)))
    st.html(ui.evidence())
    st.html(ui.results(per_day))
    st.html(ui.how())
    st.html(ui.closing(settings.llm_model, limiter.left_today(), per_day))


main()
