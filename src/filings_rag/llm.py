"""One structured call to a language model, plus token usage and latency.

Three providers, picked with llm_provider in config.py:
  - "ollama": an open model running on this machine through Ollama (https://ollama.com).
    Free, offline, and no account needed.
  - "openai": any OpenAI-compatible chat API, at llm_base_url. Groq's free plan by default: what
    the deployed app uses, since a web host can't reach this machine's GPU.
  - "anthropic": Claude through the paid Claude API.
All return JSON matching a pydantic schema, so the rest of the pipeline doesn't care which one
answered.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Protocol, TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from filings_rag.config import Settings

T = TypeVar("T", bound=BaseModel)

PROVIDERS = ("ollama", "openai", "anthropic")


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
    if settings.llm_provider == "openai":
        return OpenAICompatibleClient(settings)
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


class OpenAICompatibleClient:
    """An OpenAI-compatible chat API (Groq by default). The key comes from LLM_API_KEY, in .env
    locally or in the host's secrets when deployed; never hardcode it."""

    # Retried: HTTP 429 (after the wait the API asks for, at most 30 s; Groq's free plan
    # allows 8,000 tokens a minute, and a comparison question takes about 5,000), and Groq's
    # json_validate_failed, which its best-effort JSON mode returns now and then.
    retries = 3

    def __init__(self, settings: Settings, client: httpx.Client | None = None):
        self.settings = settings
        key = os.environ.get("LLM_API_KEY", "")
        if client is None and not key:
            raise LLMError("Set LLM_API_KEY (in .env, or the host's secrets) for the hosted model.")
        self.client = client or httpx.Client(
            base_url=settings.llm_base_url,
            headers={"Authorization": f"Bearer {key}"},
            timeout=120,
        )

    def structured(
        self, system: str, user: str, schema: type[T], max_tokens: int = 2048
    ) -> tuple[T, Usage]:
        model = self.settings.llm_model
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": schema.__name__, "schema": schema.model_json_schema()},
            },
            "temperature": 0,
            "seed": 0,
            "max_completion_tokens": max_tokens,
        }
        start = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                response = self.client.post("/chat/completions", json=body)
            except httpx.HTTPError as exc:
                raise LLMError(f"Can't reach {self.settings.llm_base_url}: {exc}") from exc
            invalid_json = response.status_code == 400 and "json_validate_failed" in response.text
            if not (response.status_code == 429 or invalid_json) or attempt == self.retries:
                break
            if response.status_code == 429:
                time.sleep(min(float(response.headers.get("retry-after", 2)), 30))
        latency_ms = (time.perf_counter() - start) * 1000

        if response.status_code == 401:
            raise LLMError("The hosted model rejected LLM_API_KEY.")
        if response.status_code == 429:
            raise LLMError("The hosted model's free rate limit is used up. Try again later.")
        if response.status_code >= 400:
            raise LLMError(f"Hosted model error {response.status_code}: {response.text[:300]}")
        data = response.json()
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise LLMError(
                f"The answer hit the {max_tokens:,}-token output limit before finishing."
            )
        try:
            reply = schema.model_validate_json(choice["message"]["content"] or "")
        except ValidationError as exc:
            raise LLMError(f"The hosted model's reply didn't match the schema: {exc}") from exc
        usage = data.get("usage") or {}
        return reply, Usage(
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
            latency_ms=latency_ms,
            model=data.get("model", model),
        )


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
