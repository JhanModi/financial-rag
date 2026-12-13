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

from filings_rag.config import get_settings  # noqa: E402  (after the secrets are in place)
from filings_rag.generation import source_label  # noqa: E402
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


def show(result: PipelineResult) -> None:
    answer = result.answer
    if answer.refused:
        st.info(answer.text)
    else:
        st.markdown(answer.text)

    cited = set(answer.cited_chunk_ids)
    if cited:
        st.markdown("**Sources**")
        for n, retrieved in enumerate(result.retrieved, start=1):
            if retrieved.chunk.id in cited:
                st.markdown(f"[{n}] {source_label(retrieved.chunk)}")

    with st.expander(f"All {len(result.retrieved)} excerpts the model was given"):
        for n, retrieved in enumerate(result.retrieved, start=1):
            mark = " (cited)" if retrieved.chunk.id in cited else ""
            st.markdown(f"**[{n}] {source_label(retrieved.chunk)}**{mark}")
            st.text(retrieved.chunk.text)

    st.caption(
        f"Search {result.retrieval_ms / 1000:.1f} s, answer {result.generation_ms / 1000:.1f} s"
        f" | {answer.input_tokens:,} tokens in, {answer.output_tokens:,} out"
    )


def main() -> None:
    st.set_page_config(page_title="10-K Q&A", page_icon=":page_facing_up:")
    settings = get_settings()
    st.title("Ask the 10-Ks")
    st.write(
        "Answers come only from the FY2024 and FY2025 annual reports (10-K filings) of Apple, "
        "Microsoft, NVIDIA, Amazon and Alphabet. Each fact cites the excerpt it came from, and "
        "when the excerpts don't hold the answer, the app says so instead of guessing."
    )

    if "visitor" not in st.session_state:
        st.session_state.visitor = uuid.uuid4().hex
    example = st.pills("Examples", EXAMPLES, label_visibility="collapsed")

    with st.form("ask"):
        question = st.text_area(
            "Question",
            value=example or "",
            max_chars=settings.app_max_question_chars,
            placeholder="e.g. What were Alphabet's capital expenditures in 2024?",
        )
        asked = st.form_submit_button("Ask", type="primary")

    limiter = load_limiter()
    if asked and question.strip():
        refusal = limiter.acquire(st.session_state.visitor)
        if refusal:
            st.warning(refusal)
        else:
            pipeline, lock = load_pipeline()
            with st.spinner("Searching the filings and writing the answer..."), lock:
                try:
                    result = pipeline.run(question.strip())
                except LLMError as exc:
                    st.error(f"The answer model failed: {exc}")
                    result = None
                except Exception:
                    log.exception("question failed")
                    st.error("Something went wrong answering that. Please try again later.")
                    result = None
            if result:
                show(result)

    st.divider()
    st.caption(
        f"Answer model: `{settings.llm_model}`. Search: dense and keyword (BM25), fused, then "
        f"reranked. Answers can be wrong; check the cited excerpts. {limiter.left_today()} of "
        f"{settings.app_questions_per_day} questions left today, across all visitors."
    )


main()
