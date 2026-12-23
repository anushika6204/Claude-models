from __future__ import annotations

import argparse
from pathlib import Path

from src.common import (
    CLAUDE_MODEL,
    DEFAULT_MAX_INPUT_TOKENS,
    JsonlTrace,
    create_anthropic_client,
    enforce_estimated_budget,
    model_call,
    require_end_turn,
)

SYSTEM_PROMPT = "You are a precise assistant. Answer the user's request clearly."


def run(
    prompt: str,
    *,
    client=None,
    trace: JsonlTrace | None = None,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
) -> str:
    if not prompt.strip():
        raise ValueError("prompt must not be empty.")
    trace = trace or JsonlTrace(Path("traces") / "task1-sdk-setup.jsonl")
    enforce_estimated_budget(prompt, max_input_tokens, trace, "task1")
    client = client or create_anthropic_client()
    response = model_call(
        lambda: client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": prompt}],
        ),
        trace=trace,
        vendor="anthropic",
        model=CLAUDE_MODEL,
        operation="messages.create",
    )
    result = require_end_turn(response, trace, "task1")
    trace.write("validated_output", task="task1", character_count=len(result))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify Claude SDK setup.")
    parser.add_argument("prompt", help="Prompt to send to Claude.")
    args = parser.parse_args()
    print(run(args.prompt))


if __name__ == "__main__":
    main()
