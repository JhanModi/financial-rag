"""Project settings.

Every experiment knob lives here, so each eval run can record exactly what it ran with.
Model names can be overridden from .env; change the rest here (or pass CLI flags) as you experiment.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(os.environ.get("FILINGS_RAG_ROOT", Path(__file__).resolve().parents[2]))
load_dotenv(PROJECT_ROOT / ".env")


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


@dataclass(frozen=True)
class Settings:
    # Corpus. fiscal_year is the calendar year the fiscal period ends in (NVIDIA's FY2025 ended
    # in January 2025). Amazon and Alphabet file their FY2026 10-Ks in early 2027, so 2024-2025
    # is the latest pair all five companies have.
    tickers: tuple[str, ...] = ("AAPL", "MSFT", "NVDA", "AMZN", "GOOGL")
    years: tuple[int, ...] = (2024, 2025)

    # Parsing: "structured" (tables row by row with column labels, page headers and footers
    # removed) or "basic" (the first version, kept so you can measure the difference).
    parser: str = "structured"

    # Chunking and retrieval: the baseline values you'll experiment with.
    # chunker: "fixed" (plain character windows), "sentences" (never cuts a sentence or table
    # row) or "sections" (the same, never crossing a 10-K Item, with chunk.section set).
    chunker: str = "sections"
    # Characters. bge-small reads at most 512 tokens and silently drops the rest. Numbers cost
    # extra tokens, so 2000-character chunks overflowed about 1 time in 5. At 1500, 0.7% do.
    chunk_size: int = 1500
    chunk_overlap: int = 200
    top_k: int = 5
    # retrieval: "dense" (embeddings), "bm25" (keywords) or "hybrid" (both, merged by
    # reciprocal rank fusion). Needs no rebuild: BM25 is built from the index when it loads.
    retrieval: str = "hybrid"
    hybrid_candidates: int = 50  # chunks each mode contributes to the fusion
    rrf_k: int = 60  # fusion constant: 1 / (rrf_k + rank) per list
    # reranker: a cross-encoder (fastembed, on the CPU) that rescores the first
    # `rerank_candidates` results of the retrieval mode before the top_k are kept, or "" for
    # none. Needs no rebuild. jina-tiny over 20 candidates: Hit@5 within one dev question of
    # 50 candidates or of bge-reranker-base, at about 1 s instead of 3 s or 18 s.
    reranker: str = "jinaai/jina-reranker-v1-tiny-en"
    rerank_candidates: int = 20
    # A question naming two or more companies gets one search per company, each with its own
    # top_k (2 x top_k excerpts in all, at most), taking turns (retrieval.py). Needs no rebuild.
    split_by_company: bool = True
    # Write out "R&D" and a few other abbreviations before searching (retrieval.py).
    spell_out_abbreviations: bool = True
    collection_name: str = "filings"
    # "rag" answers every question from retrieved excerpts. "agent" routes first (agent.py):
    # figures go to SQL over the XBRL facts (`filings-rag build-facts`), the rest to RAG.
    answerer: str = "rag"

    # Models
    embedding_model: str = field(
        default_factory=lambda: _env("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    )
    # Generation. "ollama" runs an open model on this machine's GPU through the Ollama app:
    # free and offline. qwen3.5:4b fits a 6 GB GPU and answers in about 2 seconds. "openai" calls
    # an OpenAI-compatible API at llm_base_url (Groq's free plan; key in LLM_API_KEY): the
    # deployed app's model. "anthropic" calls Claude through the paid API; set LLM_MODEL to a
    # Claude model too (claude-opus-5-5).
    llm_provider: str = field(default_factory=lambda: _env("LLM_PROVIDER", "ollama"))
    llm_model: str = field(default_factory=lambda: _env("LLM_MODEL", "qwen3.5:4b"))
    llm_base_url: str = field(
        default_factory=lambda: _env("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    )
    # Ollama only. llm_context is the context window in tokens: prompts run up to about 3,600
    # at k = 5, and Ollama rejects a longer prompt. Thinking took 25x longer on a laptop GPU
    # and sometimes ran out of tokens before answering, so it's off.
    llm_context: int = 8192
    llm_think: bool = False
    # Claude only: how hard Claude Opus 5.5 thinks ("low" to "max"; "medium" is its default).
    llm_effort: str = field(default_factory=lambda: _env("LLM_EFFORT", "medium"))

    # Evaluation
    holdout_fraction: float = 0.3
    # The answer judge (evaluation/judge.py), on its own provider, local by default, so a
    # hosted answer model is graded by the same judge as the local one. On the 63
    # hand labels, qwen3:8b and qwen3.5:4b both agree on 61, passing no wrong answer (see
    # docs/decisions.md). qwen3:8b because it isn't the answer model. Re-run
    # `filings-rag check-judge` before trusting a different judge model or prompt.
    judge_provider: str = field(default_factory=lambda: _env("JUDGE_PROVIDER", "ollama"))
    judge_model: str = field(default_factory=lambda: _env("JUDGE_MODEL", "qwen3:8b"))

    # The web app (streamlit_app.py). Groq's free plan allows about 200,000 tokens a day for
    # the hosted model, and a question uses about 2,600 (comparisons about 5,000), so the app
    # stops at 50 questions a day, across all visitors. Kept in memory: a restart resets the
    # counts, and the free plan's own limits are the backstop. No card is on the account, so
    # there is nothing to overspend.
    app_questions_per_day: int = field(
        default_factory=lambda: int(_env("APP_QUESTIONS_PER_DAY", "50"))
    )
    app_questions_per_visitor_hour: int = 10
    app_max_question_chars: int = 300

    # Not recorded with eval runs
    root: Path = PROJECT_ROOT
    sec_user_agent: str = field(
        default_factory=lambda: os.environ.get("SEC_USER_AGENT", ""), repr=False
    )

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def chunks_path(self) -> Path:
        return self.processed_dir / "chunks.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.root / "data" / "index"

    @property
    def models_dir(self) -> Path:
        """Downloaded embedding models. fastembed's default is a temp folder that gets wiped."""
        return self.root / "data" / "models"

    @property
    def facts_path(self) -> Path:
        """The financial facts tagged in the filings (xbrl.py). Committed, like the index."""
        return self.root / "data" / "facts" / "facts.sqlite"

    @property
    def facts_vectors_path(self) -> Path:
        """Embeddings of the facts catalog, for find_metrics' meaning search."""
        return self.root / "data" / "facts" / "catalog_vectors.npy"

    @property
    def eval_path(self) -> Path:
        return self.root / "data" / "eval" / "questions.jsonl"

    @property
    def judge_labels_path(self) -> Path:
        return self.root / "data" / "eval" / "judge_labels.jsonl"

    @property
    def results_dir(self) -> Path:
        return self.root / "results"

    def snapshot(self) -> dict:
        """The settings that affect results. Saved with every eval run."""
        skip = {"root", "sec_user_agent"} | {key for key in asdict(self) if key.startswith("app_")}
        return {key: value for key, value in asdict(self).items() if key not in skip}


def get_settings(**overrides) -> Settings:
    return Settings(**overrides)
