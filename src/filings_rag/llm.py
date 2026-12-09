"""Thin wrapper around the Claude API: one structured call, plus token usage and latency."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TypeVar

import anthropic
from pydantic import BaseModel

from filings_rag.config import Settings

T = TypeVar("T", bound=BaseModel)


@dataclass
class Usage:
    input_tokens: int
    output_tokens: int
    latency_ms: float
    model: str  # the model that actually answered (differs from the request after a fallback)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        # Credentials come from `ant auth login` or ANTHROPIC_API_KEY. Never hardcode a key.
        self.client = anthropic.Anthropic()

    def structured(
        self, system: str, user: str, schema: type[T], max_tokens: int = 16000
    ) -> tuple[T, Usage]:
        """Ask the model for output matching `schema` (a pydantic model with extra="forbid")."""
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
