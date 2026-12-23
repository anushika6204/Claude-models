from __future__ import annotations

import argparse
from pathlib import Path

from src.common import (
    CLAUDE_MODEL,
    DEFAULT_MAX_INPUT_TOKENS,
    JsonlTrace,
    StopReasonError,
    anthropic_text,
    create_anthropic_client,
    enforce_estimated_budget,
    model_call,
    validate_traced_text,
)


def run(
    prompt: str,
    *,
    client=None,
    trace: JsonlTrace | None = None,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
) -> str:
    if not prompt.strip():
        raise ValueError("prompt must not be empty.")
    trace = trace or JsonlTrace(Path("traces") / "task3-stop-reasons.jsonl")
    enforce_estimated_budget(prompt, max_input_tokens, trace, "task3")
    client = client or create_anthropic_client()
    response = model_call(
        lambda: client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system="You are a precise assistant. Answer directly.",
            messages=[{"role": "user", "content": prompt}],
        ),
        trace=trace,
        vendor="anthropic",
        model=CLAUDE_MODEL,
        operation="messages.create",
    )
    reason = getattr(response, "stop_reason", None)
    if reason == "end_turn":
        result = validate_traced_text(anthropic_text(response), trace, "task3")
        trace.write("stop_reason", task="task3", reason="end_turn", status="accepted")
        return result
    if reason == "max_tokens":
        trace.write("stop_reason", task="task3", reason="max_tokens", status="rejected")
        raise StopReasonError("Claude reached max_tokens; partial output was not returned.")
    if reason == "tool_use":
        trace.write("stop_reason", task="task3", reason="tool_use", status="rejected")
        raise StopReasonError(
            "Claude requested tool use, but this task is configured for text-only responses."
        )
    trace.write("stop_reason", task="task3", reason=str(reason), status="rejected")
    raise StopReasonError(f"Unsupported Claude stop reason: {reason!r}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Claude with explicit stop handling.")
    parser.add_argument("prompt")
    args = parser.parse_args()
    print(run(args.prompt))


if __name__ == "__main__":
    main()
