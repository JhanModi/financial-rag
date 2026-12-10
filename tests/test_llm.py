from types import SimpleNamespace

import anthropic
import ollama
import pytest
from pydantic import BaseModel, ConfigDict

from filings_rag.config import get_settings
from filings_rag.llm import ClaudeClient, LLMError, OllamaClient, load_llm

JSON = '{"answer": "42", "refused": false}'


class Reply(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    refused: bool


class FakeEndpoint:
    """Stands in for client.chat (Ollama) or client.beta.messages.create (Claude)."""

    def __init__(self, result):
        self.result = result
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


# Ollama


def ollama_response(done_reason="stop", content=JSON):
    return SimpleNamespace(
        message=SimpleNamespace(content=content, thinking=None),
        done_reason=done_reason,
        prompt_eval_count=2450,
        eval_count=66,
    )


def ollama_client(monkeypatch, result) -> tuple[OllamaClient, FakeEndpoint]:
    chat = FakeEndpoint(result)
    monkeypatch.setattr(ollama, "Client", lambda **kwargs: SimpleNamespace(chat=chat))
    return OllamaClient(get_settings(llm_provider="ollama")), chat


def test_ollama_request_asks_for_json_matching_the_schema(monkeypatch):
    client, chat = ollama_client(monkeypatch, ollama_response())
    reply, usage = client.structured("system prompt", "user prompt", Reply)
    settings = get_settings()
    assert reply == Reply(answer="42", refused=False)
    assert (usage.input_tokens, usage.output_tokens) == (2450, 66)
    sent = chat.kwargs
    assert sent["model"] == settings.llm_model
    assert sent["messages"] == [
        {"role": "system", "content": "system prompt"},
        {"role": "user", "content": "user prompt"},
    ]
    assert sent["format"]["additionalProperties"] is False
    assert sent["think"] is settings.llm_think
    assert sent["options"]["num_ctx"] == settings.llm_context
    assert sent["options"]["temperature"] == 0


@pytest.mark.parametrize(
    ("result", "message"),
    [
        (ConnectionError("refused"), "Start the Ollama app"),
        (ollama.ResponseError("model not found", 404), "ollama pull"),
        (ollama.ResponseError("the prompt is longer than the context length", 400), "llm_context"),
        (ollama_response(done_reason="length", content=""), "output limit"),
    ],
)
def test_ollama_failures_say_what_to_do(monkeypatch, result, message):
    client, _ = ollama_client(monkeypatch, result)
    with pytest.raises(LLMError, match=message):
        client.structured("s", "u", Reply)


# Claude


def claude_response(stop_reason="end_turn"):
    return SimpleNamespace(
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        content=[
            SimpleNamespace(type="thinking", thinking=""),  # Opus 5.5 always thinks first
            SimpleNamespace(type="text", text=JSON),
        ],
        usage=SimpleNamespace(input_tokens=1500, output_tokens=60),
        model="claude-opus-5-5",
    )


def claude_client(monkeypatch, result) -> tuple[ClaudeClient, FakeEndpoint]:
    create = FakeEndpoint(result)
    fake = SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(create=create)))
    monkeypatch.setattr(anthropic, "Anthropic", lambda: fake)
    settings = get_settings(llm_provider="anthropic", llm_model="claude-opus-5-5")
    return ClaudeClient(settings), create


def test_claude_request_asks_for_json_matching_the_schema(monkeypatch):
    client, create = claude_client(monkeypatch, claude_response())
    reply, usage = client.structured("system prompt", "user prompt", Reply)
    assert reply == Reply(answer="42", refused=False)
    assert (usage.input_tokens, usage.output_tokens, usage.model) == (1500, 60, "claude-opus-5-5")
    sent = create.kwargs
    assert sent["model"] == "claude-opus-5-5"
    assert sent["system"] == "system prompt"
    assert sent["messages"] == [{"role": "user", "content": "user prompt"}]
    assert sent["output_config"]["effort"] == get_settings().llm_effort
    assert sent["output_config"]["format"]["schema"]["additionalProperties"] is False
    assert sent["fallbacks"] == "default"


@pytest.mark.parametrize(
    ("stop_reason", "message"), [("refusal", "declined.*cyber"), ("max_tokens", "max_tokens")]
)
def test_unfinished_claude_replies_are_errors(monkeypatch, stop_reason, message):
    client, _ = claude_client(monkeypatch, claude_response(stop_reason=stop_reason))
    with pytest.raises(LLMError, match=message):
        client.structured("s", "u", Reply)


# Choosing a provider


def test_the_provider_comes_from_config(monkeypatch):
    monkeypatch.setattr(ollama, "Client", lambda **kwargs: SimpleNamespace(chat=None))
    assert isinstance(load_llm(get_settings(llm_provider="ollama")), OllamaClient)
    with pytest.raises(ValueError, match="Choose one of: ollama, anthropic"):
        load_llm(get_settings(llm_provider="openai"))
