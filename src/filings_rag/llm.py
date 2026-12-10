"""One structured call to a language model, plus token usage and latency.

Two providers, picked with llm_provider in config.py:
  - "ollama": an open model running on this machine through Ollama (https://ollama.com).
    Free, offline, and no account needed.
  - "anthropic": Claude through the paid Claude API.
Both return JSON matching a pydantic schema, so the rest of the pipeline doesn't care which one
answered.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Protocol, TypeVar

from pydantic import BaseModel

from filings_rag.config import Settings

T = TypeVar("T", bound=BaseModel)

PROVIDERS = ("ollama", "anthropic")


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str  # the model that actually answered (differs from the request after a fallback)


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    """What generation needs from a model. Tests pass a fake with the same method."""

    def structured(self, system: str, user: str, schema: type[T]) -> tuple[T, Usage]: ...


def load_llm(settings: Settings) -> LLM:
    if settings.llm_provider == "ollama":
        return OllamaClient(settings)
    if settings.llm_provider == "anthropic":
        return ClaudeClient(settings)
    raise ValueError(
        f"Unknown llm_provider {settings.llm_provider!r}. Choose one of: {', '.join(PROVIDERS)}"
    )


class OllamaClient:
    """An open model served by the Ollama app on this machine (localhost:11434 by default, or
    OLLAMA_HOST)."""

    def __init__(self, settings: Settings):
        import ollama  # imported here so the Claude path doesn't need it

        self.settings = settings
        self.ollama = ollama
        self.client = ollama.Client(timeout=600)

    def structured(
        self, system: str, user: str, schema: type[T], max_tokens: int = 2048
    ) -> tuple[T, Usage]:
        model = self.settings.llm_model
        start = time.perf_counter()
        try:
            response = self.client.chat(
                model=model,
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                format=schema.model_json_schema(),  # Ollama constrains the output to this schema
                think=self.settings.llm_think,
                options={
                    "num_ctx": self.settings.llm_context,
                    "num_predict": max_tokens,
                    "temperature": 0,  # the same question gets the same answer, so evals repeat
                    "seed": 0,
                },
            )
        except ConnectionError as exc:
            raise LLMError("Can't reach Ollama. Start the Ollama app and try again.") from exc
        except self.ollama.ResponseError as exc:
            if exc.status_code == 404:
                raise LLMError(f"Ollama doesn't have {model}. Run `ollama pull {model}`.") from exc
            if "context length" in str(exc):
                raise LLMError(
                    f"The prompt is longer than the {self.settings.llm_context:,}-token context. "
                    "Raise llm_context in config.py, or retrieve fewer chunks."
                ) from exc
            raise LLMError(f"Ollama error: {exc}") from exc
        latency_ms = (time.perf_counter() - start) * 1000

        if response.done_reason == "length":
            raise LLMError(
                f"The answer hit the {max_tokens:,}-token output limit before finishing."
            )
        usage = Usage(
            input_tokens=response.prompt_eval_count or 0,
            output_tokens=response.eval_count or 0,
            latency_ms=latency_ms,
            model=model,
        )
        return schema.model_validate_json(response.message.content), usage


class ClaudeClient:
    """Claude through the paid API. Credentials come from `ant auth login` or ANTHROPIC_API_KEY;
    never hardcode a key."""

    def __init__(self, settings: Settings):
        import anthropic  # imported here so the Ollama path doesn't load it

        self.settings = settings
        self.client = anthropic.Anthropic()

    def structured(
        self, system: str, user: str, schema: type[T], max_tokens: int = 16000
    ) -> tuple[T, Usage]:
        start = time.perf_counter()
        response = self.client.beta.messages.create(
            model=self.settings.llm_model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={
                "effort": self.settings.llm_effort,
                "format": {"type": "json_schema", "schema": schema.model_json_schema()},
            },
            # If a safety classifier declines, the API retries on a fallback model in the same call.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        latency_ms = (time.perf_counter() - start) * 1000

        if response.stop_reason == "refusal":
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise LLMError(f"The model declined this request (category: {category}).")
        if response.stop_reason == "max_tokens":
            raise LLMError("The response hit max_tokens before finishing. Raise max_tokens.")

        text = next(block.text for block in response.content if block.type == "text")
        usage = Usage(
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency_ms,
            model=response.model,
        )
        return schema.model_validate_json(text), usage
