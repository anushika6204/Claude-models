from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.common import (
    CLAUDE_MODEL,
    DEFAULT_MAX_INPUT_TOKENS,
    HopLimitError,
    JsonlTrace,
    StopReasonError,
    anthropic_text,
    create_anthropic_client,
    enforce_estimated_budget,
    model_call,
    validate_traced_text,
)

WORD_COUNT_TOOL = {
    "name": "word_count",
    "description": "Count whitespace-separated words in text.",
    "input_schema": {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    },
}


def word_count(text: str) -> str:
    if not isinstance(text, str):
        raise ValueError("word_count text input must be a string.")
    return str(len(text.split()))


def _execute_tool(block: Any, trace: JsonlTrace) -> dict[str, str]:
    name = getattr(block, "name", None)
    tool_id = getattr(block, "id", None)
    payload = getattr(block, "input", None)
    if name != "word_count":
        raise ValueError(f"Unsupported tool requested by model: {name!r}.")
    if not isinstance(tool_id, str) or not tool_id:
        raise ValueError("tool_use block is missing its id.")
    if not isinstance(payload, dict) or set(payload) != {"text"}:
        raise ValueError("word_count input must contain exactly one 'text' field.")
    result = word_count(payload["text"])
    trace.write(
        "tool_call",
        tool_name=name,
        tool_use_id=tool_id,
        status="success",
        input_characters=len(payload["text"]),
    )
    return {"type": "tool_result", "tool_use_id": tool_id, "content": result}


def run(
    goal: str,
    *,
    client=None,
    trace: JsonlTrace | None = None,
    max_hops: int = 5,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
) -> str:
    if not goal.strip():
        raise ValueError("goal must not be empty.")
    if max_hops < 1:
        raise ValueError("max_hops must be at least 1.")
    trace = trace or JsonlTrace(Path("traces") / "task2-tool-use.jsonl")
    enforce_estimated_budget(goal, max_input_tokens, trace, "task2")
    client = client or create_anthropic_client()
    messages: list[dict[str, Any]] = [{"role": "user", "content": goal}]
    for hop in range(1, max_hops + 1):
        response = model_call(
            lambda: client.messages.create(
                model=CLAUDE_MODEL,
                max_tokens=1024,
                system="You are a precise agent. Use tools when useful.",
                tools=[WORD_COUNT_TOOL],
                messages=messages,
            ),
            trace=trace,
            vendor="anthropic",
            model=CLAUDE_MODEL,
            operation="messages.create",
        )
        reason = getattr(response, "stop_reason", None)
        messages.append({"role": "assistant", "content": response.content})
        if reason == "end_turn":
            result = validate_traced_text(anthropic_text(response), trace, "task2")
            trace.write("validated_output", task="task2", character_count=len(result))
            return result
        if reason == "max_tokens":
            raise StopReasonError("Claude reached max_tokens before completing the tool task.")
        if reason == "tool_use":
            tool_results = [
                _execute_tool(block, trace)
                for block in response.content
                if getattr(block, "type", None) == "tool_use"
            ]
            if not tool_results:
                raise StopReasonError("Claude reported tool_use without a tool_use block.")
            messages.append({"role": "user", "content": tool_results})
            trace.write("tool_round", hop=hop, result_count=len(tool_results))
            continue
        raise StopReasonError(f"Unsupported Claude stop reason: {reason!r}.")
    trace.write("hop_limit_reached", task="task2", max_hops=max_hops)
    raise HopLimitError(f"Tool loop reached its {max_hops}-hop limit.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Claude with word_count tool use.")
    parser.add_argument("goal", help="Goal for the tool-using agent.")
    parser.add_argument("--max-hops", type=int, default=5)
    args = parser.parse_args()
    print(run(args.goal, max_hops=args.max_hops))


if __name__ == "__main__":
    main()
