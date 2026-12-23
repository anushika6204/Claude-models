from __future__ import annotations

import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from src.common import (
    BudgetExceededError,
    DocumentSizeError,
    HopLimitError,
    InvalidModelOutputError,
    StopReasonError,
)
from src.task1_sdk_setup import run as run_setup
from src.task2_tool_use import run as run_tools
from src.task3_stop_reasons import run as run_stop_reasons
from src.task4_long_context import run_document
from src.task5_cross_vendor import compare


def response(text: str = "ok", reason: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=[SimpleNamespace(type="text", text=text)],
        stop_reason=reason,
        usage=SimpleNamespace(input_tokens=100_000, output_tokens=20),
    )


class MessagesFake:
    def __init__(self, responses, token_count: int = 100_100):
        self.responses = list(responses)
        self.token_count = token_count
        self.create_calls = []
        self.count_calls = []

    def create(self, **kwargs):
        self.create_calls.append(copy.deepcopy(kwargs))
        return self.responses.pop(0)

    def count_tokens(self, **kwargs):
        self.count_calls.append(kwargs)
        return SimpleNamespace(input_tokens=self.token_count)


class ChatCompletionsFake:
    def __init__(self):
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="answer"))],
            usage=SimpleNamespace(prompt_tokens=12, completion_tokens=4),
        )


def trace_at(tmp_path: Path, name: str = "trace.jsonl"):
    from src.common import JsonlTrace

    return JsonlTrace(tmp_path / name)


def test_task1_uses_top_level_system_parameter_and_validates(tmp_path):
    messages = MessagesFake([response("hello")])
    actual = run_setup("Say hello", client=SimpleNamespace(messages=messages), trace=trace_at(tmp_path))
    assert actual == "hello"
    request = messages.create_calls[0]
    assert request["system"]
    assert all(item["role"] != "system" for item in request["messages"])


def test_task1_rejects_non_end_turn_response(tmp_path):
    messages = MessagesFake([response("partial", reason="max_tokens")])
    with pytest.raises(StopReasonError):
        run_setup("Say hello", client=SimpleNamespace(messages=messages), trace=trace_at(tmp_path))


def test_task1_rejects_over_budget_prompt_before_model_call(tmp_path):
    messages = MessagesFake([])
    with pytest.raises(BudgetExceededError):
        run_setup(
            "long prompt",
            client=SimpleNamespace(messages=messages),
            trace=trace_at(tmp_path),
            max_input_tokens=10,
        )
    assert messages.create_calls == []


def test_task2_returns_tool_result_in_next_turn(tmp_path):
    tool_use = SimpleNamespace(
        type="tool_use",
        id="tool-1",
        name="word_count",
        input={"text": "one two three"},
    )
    messages = MessagesFake(
        [
            SimpleNamespace(content=[tool_use], stop_reason="tool_use"),
            response("3 words"),
        ]
    )
    assert run_tools(
        "Count three words",
        client=SimpleNamespace(messages=messages),
        trace=trace_at(tmp_path),
    ) == "3 words"
    continuation = messages.create_calls[1]["messages"][-1]
    assert continuation["role"] == "user"
    assert continuation["content"] == [
        {"type": "tool_result", "tool_use_id": "tool-1", "content": "3"}
    ]


def test_task2_hard_caps_tool_hops(tmp_path):
    tool_use = SimpleNamespace(
        type="tool_use", id="tool-1", name="word_count", input={"text": "one"}
    )
    messages = MessagesFake(
        [SimpleNamespace(content=[tool_use], stop_reason="tool_use")]
    )
    trace = trace_at(tmp_path)
    with pytest.raises(HopLimitError):
        run_tools(
            "Count this",
            max_hops=1,
            client=SimpleNamespace(messages=messages),
            trace=trace,
        )
    assert "hop_limit_reached" in trace.path.read_text(encoding="utf-8")


@pytest.mark.parametrize("reason", ["max_tokens", "tool_use"])
def test_task3_rejects_non_final_stop_reasons(tmp_path, reason):
    messages = MessagesFake([response("incomplete", reason=reason)])
    with pytest.raises(StopReasonError):
        run_stop_reasons(
            "Answer",
            client=SimpleNamespace(messages=messages),
            trace=trace_at(tmp_path, f"{reason}.jsonl"),
        )


def test_task3_accepts_end_turn(tmp_path):
    messages = MessagesFake([response("complete")])
    assert run_stop_reasons(
        "Answer",
        client=SimpleNamespace(messages=messages),
        trace=trace_at(tmp_path),
    ) == "complete"


def test_task4_reports_usage_latency_and_cost_after_token_count(tmp_path):
    messages = MessagesFake([response("summary")], token_count=100_100)
    result = run_document(
        "document contents",
        client=SimpleNamespace(messages=messages),
        trace=trace_at(tmp_path),
    )
    assert result.text == "summary"
    assert result.input_tokens == 100_000
    assert result.output_tokens == 20
    assert result.latency_seconds >= 0
    assert result.cost_usd > 0
    assert messages.count_calls[0]["system"]


def test_task4_rejects_document_under_100k_tokens(tmp_path):
    messages = MessagesFake([], token_count=99_999)
    with pytest.raises(DocumentSizeError):
        run_document(
            "short document",
            client=SimpleNamespace(messages=messages),
            trace=trace_at(tmp_path),
        )
    assert messages.create_calls == []


def test_task4_rejects_document_over_budget(tmp_path):
    messages = MessagesFake([], token_count=180_001)
    with pytest.raises(BudgetExceededError):
        run_document(
            "large document",
            client=SimpleNamespace(messages=messages),
            trace=trace_at(tmp_path),
        )
    assert messages.create_calls == []


def test_task5_compares_exactly_ten_prompts(tmp_path):
    claude_messages = MessagesFake([response(f"answer {i}") for i in range(10)])
    openai_chat = ChatCompletionsFake()
    rows = compare(
        claude_client=SimpleNamespace(messages=claude_messages),
        openai_client=SimpleNamespace(
            chat=SimpleNamespace(completions=openai_chat)
        ),
        trace=trace_at(tmp_path),
    )
    assert len(rows) == 10
    assert all(row["exact_match"] is False for row in rows)
    assert len(openai_chat.calls) == 10


def test_task5_rejects_non_ten_prompt_input(tmp_path):
    with pytest.raises(ValueError, match="exactly 10"):
        compare(
            prompts=("one",),
            claude_client=object(),
            openai_client=object(),
            trace=trace_at(tmp_path),
        )


def test_model_output_is_not_returned_when_empty(tmp_path):
    messages = MessagesFake([response("   ")])
    trace = trace_at(tmp_path)
    with pytest.raises(InvalidModelOutputError):
        run_setup(
            "Say hello",
            client=SimpleNamespace(messages=messages),
            trace=trace,
        )
    events = [json.loads(line)["event"] for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert "output_quarantined" in events


def test_timeout_is_retried_and_traced(tmp_path, monkeypatch):
    from src import common

    attempts = 0

    def timeout():
        nonlocal attempts
        attempts += 1
        raise TimeoutError("request timed out")

    trace = trace_at(tmp_path)
    monkeypatch.setattr(common.time, "sleep", lambda _seconds: None)
    with pytest.raises(TimeoutError):
        common.model_call(
            timeout,
            trace=trace,
            vendor="test",
            model="fake",
            operation="fake.create",
            max_attempts=2,
        )
    events = [json.loads(line)["event"] for line in trace.path.read_text(encoding="utf-8").splitlines()]
    assert attempts == 2
    assert events.count("timeout_fired") == 2
    assert "retry_exhausted" in events
