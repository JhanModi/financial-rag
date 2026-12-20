from types import SimpleNamespace

import anthropic
import ollama
import pytest
from pydantic import BaseModel, ConfigDict

from filings_rag.config import get_settings
from filings_rag.llm import ClaudeClient, LLMError, OllamaClient, OpenAICompatibleClient, load_llm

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
    with pytest.raises(ValueError, match="Choose one of: ollama, openai, anthropic"):
        load_llm(get_settings(llm_provider="gemini"))


# OpenAI-compatible (Groq)


def hosted(handler, **overrides):
    """A client whose HTTP calls go to `handler` instead of the network."""
    import httpx

    settings = get_settings(llm_provider="openai", llm_model="openai/gpt-oss-20b", **overrides)
    transport = httpx.MockTransport(handler)
    client = httpx.Client(base_url=settings.llm_base_url, transport=transport)
    return OpenAICompatibleClient(settings, client=client)


def completion(content=JSON, finish_reason="stop"):
    import httpx

    body = {
        "model": "openai/gpt-oss-20b",
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": 120, "completion_tokens": 9},
    }
    return httpx.Response(200, json=body)


def test_hosted_request_asks_for_json_matching_the_schema():
    import json

    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        return completion()

    reply, usage = hosted(handler).structured("Be brief.", "What is 6 x 7?", Reply)
    assert reply == Reply(answer="42", refused=False)
    assert (usage.input_tokens, usage.output_tokens) == (120, 9)
    [body] = sent
    assert body["model"] == "openai/gpt-oss-20b"
    assert body["messages"][0] == {"role": "system", "content": "Be brief."}
    assert body["response_format"]["json_schema"]["schema"] == Reply.model_json_schema()
    assert body["temperature"] == 0


def test_hosted_rate_limits_are_retried_then_reported(monkeypatch):
    import httpx

    monkeypatch.setattr("filings_rag.llm.time.sleep", lambda s: None)
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(429, headers={"retry-after": "1"})

    with pytest.raises(LLMError, match="rate limit"):
        hosted(handler).structured("s", "u", Reply)
    assert len(calls) == 4  # the first try and three retries


@pytest.mark.parametrize(
    ("response", "message"),
    [
        ("401", "rejected LLM_API_KEY"),
        ("length", "output limit"),
        ("bad json", "didn't match the schema"),
    ],
)
def test_hosted_failures_say_what_happened(response, message):
    import httpx

    def handler(request):
        if response == "401":
            return httpx.Response(401, json={"error": "invalid key"})
        if response == "length":
            return completion(finish_reason="length")
        return completion(content='{"answer": 42}')

    with pytest.raises(LLMError, match=message):
        hosted(handler).structured("s", "u", Reply)


def test_the_hosted_model_needs_a_key(monkeypatch):
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    with pytest.raises(LLMError, match="LLM_API_KEY"):
        load_llm(get_settings(llm_provider="openai"))


def test_hosted_invalid_json_is_retried():
    import httpx

    replies = [httpx.Response(400, json={"error": {"code": "json_validate_failed"}}), completion()]
    reply, _ = hosted(lambda request: replies.pop(0)).structured("s", "u", Reply)
    assert reply.answer == "42"


# Tool calls (the agent)

QUERY = {"type": "object", "properties": {"query": {"type": "string"}}}
TOOLS = [{"name": "run_sql", "description": "Run SQL.", "parameters": QUERY}]


def tool_transcript():
    from filings_rag.llm import ToolCall

    sql = ToolCall("call_1", "run_sql", {"query": "SELECT 1"})
    return [
        {"role": "user", "content": "Question?"},
        {"role": "assistant", "content": "", "calls": [sql]},
        {"role": "tool", "call": sql, "content": '{"rows": [[1]]}'},
    ]


def tool_completion(calls, content=None):
    import httpx

    message = {"role": "assistant", "content": content, "tool_calls": calls}
    body = {"model": "openai/gpt-oss-20b", "choices": [{"message": message, "finish_reason":
            "tool_calls"}], "usage": {"prompt_tokens": 300, "completion_tokens": 20}}  # fmt: skip
    return httpx.Response(200, json=body)


def test_hosted_tool_calls_round_trip():
    import json

    sent = []

    def handler(request):
        sent.append(json.loads(request.content))
        call = {"id": "call_2", "type": "function",
                "function": {"name": "run_sql", "arguments": '{"query": "SELECT 2"}'}}  # fmt: skip
        return tool_completion([call])

    turn = hosted(handler).chat("Use tools.", tool_transcript(), TOOLS)
    [call] = turn.calls
    assert (call.id, call.name, call.arguments) == ("call_2", "run_sql", {"query": "SELECT 2"})
    assert (turn.usage.input_tokens, turn.usage.output_tokens) == (300, 20)
    [body] = sent
    assert body["tools"] == [{"type": "function", "function": TOOLS[0]}]
    assert body["tool_choice"] == "required"
    system, user, assistant, tool = body["messages"]
    assert system == {"role": "system", "content": "Use tools."}
    assert assistant["tool_calls"][0]["function"] == {
        "name": "run_sql",
        "arguments": '{"query": "SELECT 1"}',
    }
    assert tool == {"role": "tool", "tool_call_id": "call_1", "content": '{"rows": [[1]]}'}


def test_hosted_tool_call_failures_are_retried_and_bad_arguments_kept():
    import httpx

    bad = {"id": "c", "type": "function", "function": {"name": "run_sql", "arguments": "{oops"}}
    replies = [httpx.Response(400, json={"error": {"code": "tool_use_failed"}}),
               tool_completion([bad])]  # fmt: skip
    turn = hosted(lambda request: replies.pop(0)).chat("s", tool_transcript(), TOOLS)
    assert turn.calls[0].arguments == {"_unparsed": "{oops"}


def test_ollama_tool_calls_round_trip(monkeypatch):
    function = SimpleNamespace(name="run_sql", arguments={"query": "SELECT 2"})
    response = SimpleNamespace(
        message=SimpleNamespace(content="", tool_calls=[SimpleNamespace(function=function)]),
        done_reason="stop",
        prompt_eval_count=300,
        eval_count=20,
    )
    client, chat = ollama_client(monkeypatch, response)
    turn = client.chat("Use tools.", tool_transcript(), TOOLS)
    assert [(c.name, c.arguments) for c in turn.calls] == [("run_sql", {"query": "SELECT 2"})]
    sent = chat.kwargs
    assert sent["tools"] == [{"type": "function", "function": TOOLS[0]}]
    _, _, assistant, tool = sent["messages"]
    sent_call = {"function": {"name": "run_sql", "arguments": {"query": "SELECT 1"}}}
    assert assistant["tool_calls"] == [sent_call]
    assert tool == {"role": "tool", "content": '{"rows": [[1]]}', "tool_name": "run_sql"}


def test_claude_says_the_agent_needs_another_provider(monkeypatch):
    client, _ = claude_client(monkeypatch, claude_response())
    with pytest.raises(LLMError, match="ollama or openai"):
        client.chat("s", [], TOOLS)
