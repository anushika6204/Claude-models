from __future__ import annotations

import argparse
import time
from pathlib import Path

from src.common import (
    CLAUDE_INPUT_USD_PER_MILLION,
    CLAUDE_MODEL,
    CLAUDE_OUTPUT_USD_PER_MILLION,
    JsonlTrace,
    DocumentSizeError,
    BudgetExceededError,
    ModelResult,
    calculate_cost,
    create_anthropic_client,
    model_call,
    usage_counts,
    validate_traced_text,
)

MIN_DOCUMENT_TOKENS = 100_000
DEFAULT_MAX_INPUT_TOKENS = 180_000
SYSTEM_PROMPT = "Analyze the supplied document and return a concise, evidence-based summary."


def run_document(
    document: str,
    *,
    client=None,
    trace: JsonlTrace | None = None,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
) -> ModelResult:
    if not document.strip():
        raise ValueError("document must not be empty.")
    if max_input_tokens < MIN_DOCUMENT_TOKENS:
        raise ValueError(f"max_input_tokens must be at least {MIN_DOCUMENT_TOKENS}.")
    trace = trace or JsonlTrace(Path("traces") / "task4-long-context.jsonl")
    client = client or create_anthropic_client()
    messages = [{"role": "user", "content": document}]
    started = time.perf_counter()
    token_count = model_call(
        lambda: client.messages.count_tokens(
            model=CLAUDE_MODEL,
            system=SYSTEM_PROMPT,
            messages=messages,
        ),
        trace=trace,
        vendor="anthropic",
        model=CLAUDE_MODEL,
        operation="messages.count_tokens",
    )
    input_tokens = getattr(token_count, "input_tokens", None)
    if not isinstance(input_tokens, int) or input_tokens < 0:
        raise ValueError("Claude token-count response did not contain valid input_tokens.")
    if input_tokens < MIN_DOCUMENT_TOKENS:
        trace.write(
            "document_rejected",
            task="task4",
            input_tokens=input_tokens,
            minimum_tokens=MIN_DOCUMENT_TOKENS,
        )
        raise DocumentSizeError(
            f"Counted {input_tokens} input tokens; at least {MIN_DOCUMENT_TOKENS} are required."
        )
    if input_tokens > max_input_tokens:
        trace.write(
            "budget_rejected",
            task="task4",
            input_tokens=input_tokens,
            max_input_tokens=max_input_tokens,
        )
        raise BudgetExceededError(
            f"Counted input ({input_tokens}) exceeds budget ({max_input_tokens})."
        )
    response = model_call(
        lambda: client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=2048,
            system=SYSTEM_PROMPT,
            messages=messages,
        ),
        trace=trace,
        vendor="anthropic",
        model=CLAUDE_MODEL,
        operation="messages.create",
    )
    if getattr(response, "stop_reason", None) != "end_turn":
        raise ValueError(
            f"Long-context task did not complete (stop_reason={getattr(response, 'stop_reason', None)!r})."
        )
    text = validate_traced_text(
        "".join(
            block.text
            for block in response.content
            if getattr(block, "type", None) == "text"
        ),
        trace,
        "task4",
    )
    actual_input_tokens, output_tokens = usage_counts(response.usage)
    cost = calculate_cost(
        actual_input_tokens,
        output_tokens,
        CLAUDE_INPUT_USD_PER_MILLION,
        CLAUDE_OUTPUT_USD_PER_MILLION,
    )
    latency = time.perf_counter() - started
    result = ModelResult(
        text=text,
        input_tokens=actual_input_tokens,
        output_tokens=output_tokens,
        latency_seconds=latency,
        cost_usd=cost,
    )
    trace.write(
        "long_context_result",
        task="task4",
        input_tokens=actual_input_tokens,
        output_tokens=output_tokens,
        latency_seconds=round(latency, 6),
        cost_usd=round(cost, 9),
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize a document of at least 100k tokens.")
    parser.add_argument("document", type=Path, help="UTF-8 document file.")
    parser.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    args = parser.parse_args()
    result = run_document(
        args.document.read_text(encoding="utf-8"),
        max_input_tokens=args.max_input_tokens,
    )
    print(
        f"input_tokens={result.input_tokens} output_tokens={result.output_tokens} "
        f"latency_seconds={result.latency_seconds:.3f} cost_usd={result.cost_usd:.6f}"
    )
    print(result.text)


if __name__ == "__main__":
    main()
