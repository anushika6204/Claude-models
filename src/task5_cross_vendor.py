from __future__ import annotations

import argparse
import csv
import io
import time
from pathlib import Path
from typing import Any

from src.common import (
    CLAUDE_INPUT_USD_PER_MILLION,
    CLAUDE_MODEL,
    CLAUDE_OUTPUT_USD_PER_MILLION,
    DEFAULT_MAX_INPUT_TOKENS,
    OPENAI_INPUT_USD_PER_MILLION,
    OPENAI_MODEL,
    OPENAI_OUTPUT_USD_PER_MILLION,
    JsonlTrace,
    ModelResult,
    calculate_cost,
    create_anthropic_client,
    create_openai_client,
    enforce_estimated_budget,
    model_call,
    openai_usage_counts,
    require_end_turn,
    usage_counts,
    validate_traced_text,
)

PROMPTS = (
    "Explain the difference between a list and a tuple in Python in two sentences.",
    "Return exactly three practical ways to reduce flaky automated tests.",
    "Summarize this sentence in five words: Clear logs make failures easier to debug.",
    "What is the time complexity of binary search, and what assumption does it require?",
    "Give a minimal Python function that returns the larger of two integers.",
    "Name two advantages and one limitation of caching.",
    "Convert the phrase 'model output' to uppercase and return nothing else.",
    "Explain why an API client should use a request timeout.",
    "Give one example of a boundary-value test for a function accepting percentages.",
    "Describe one measurable signal that could reveal a retry storm.",
)


def _run_claude(prompt: str, client: Any, trace: JsonlTrace) -> ModelResult:
    started = time.perf_counter()
    response = model_call(
        lambda: client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=512,
            system="Answer accurately and concisely.",
            messages=[{"role": "user", "content": prompt}],
        ),
        trace=trace,
        vendor="anthropic",
        model=CLAUDE_MODEL,
        operation="messages.create",
    )
    text = require_end_turn(response, trace, "task5")
    input_tokens, output_tokens = usage_counts(response.usage)
    return ModelResult(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_seconds=time.perf_counter() - started,
        cost_usd=calculate_cost(
            input_tokens,
            output_tokens,
            CLAUDE_INPUT_USD_PER_MILLION,
            CLAUDE_OUTPUT_USD_PER_MILLION,
        ),
    )


def _run_openai(prompt: str, client: Any, trace: JsonlTrace) -> ModelResult:
    started = time.perf_counter()
    response = model_call(
        lambda: client.chat.completions.create(
            model=OPENAI_MODEL,
            max_tokens=512,
            temperature=0,
            messages=[
                {"role": "system", "content": "Answer accurately and concisely."},
                {"role": "user", "content": prompt},
            ],
        ),
        trace=trace,
        vendor="openai",
        model=OPENAI_MODEL,
        operation="chat.completions.create",
    )
    content = response.choices[0].message.content or ""
    text = validate_traced_text(content, trace, "task5")
    input_tokens, output_tokens = openai_usage_counts(response.usage)
    return ModelResult(
        text=text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_seconds=time.perf_counter() - started,
        cost_usd=calculate_cost(
            input_tokens,
            output_tokens,
            OPENAI_INPUT_USD_PER_MILLION,
            OPENAI_OUTPUT_USD_PER_MILLION,
        ),
    )


def compare(
    prompts: tuple[str, ...] = PROMPTS,
    *,
    claude_client=None,
    openai_client=None,
    trace: JsonlTrace | None = None,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
) -> list[dict[str, Any]]:
    if len(prompts) != 10:
        raise ValueError("The cross-vendor assessment requires exactly 10 prompts.")
    trace = trace or JsonlTrace(Path("traces") / "task5-cross-vendor.jsonl")
    for prompt in prompts:
        if not prompt.strip():
            raise ValueError("Comparison prompts must not be empty.")
        enforce_estimated_budget(prompt, max_input_tokens, trace, "task5")
    claude_client = claude_client or create_anthropic_client()
    openai_client = openai_client or create_openai_client()
    rows: list[dict[str, Any]] = []
    for index, prompt in enumerate(prompts, start=1):
        claude = _run_claude(prompt, claude_client, trace)
        openai_result = _run_openai(prompt, openai_client, trace)
        row = {
            "prompt_index": index,
            "claude_text": claude.text,
            "openai_text": openai_result.text,
            "exact_match": claude.text == openai_result.text,
            "word_delta": abs(len(claude.text.split()) - len(openai_result.text.split())),
            "claude_latency_seconds": claude.latency_seconds,
            "openai_latency_seconds": openai_result.latency_seconds,
            "claude_cost_usd": claude.cost_usd,
            "openai_cost_usd": openai_result.cost_usd,
            "claude_input_tokens": claude.input_tokens,
            "openai_input_tokens": openai_result.input_tokens,
        }
        rows.append(row)
        trace.write(
            "comparison",
            prompt_index=index,
            exact_match=row["exact_match"],
            word_delta=row["word_delta"],
            claude_latency_seconds=round(claude.latency_seconds, 6),
            openai_latency_seconds=round(openai_result.latency_seconds, 6),
            claude_cost_usd=round(claude.cost_usd, 9),
            openai_cost_usd=round(openai_result.cost_usd, 9),
        )
    return rows


def render_table(rows: list[dict[str, Any]]) -> str:
    output = io.StringIO()
    writer = csv.writer(output, delimiter="\t", lineterminator="\n")
    writer.writerow(
        [
            "prompt",
            "claude_latency_s",
            "openai_latency_s",
            "claude_cost_usd",
            "openai_cost_usd",
            "exact_match",
            "word_delta",
        ]
    )
    for row in rows:
        writer.writerow(
            [
                row["prompt_index"],
                f'{row["claude_latency_seconds"]:.3f}',
                f'{row["openai_latency_seconds"]:.3f}',
                f'{row["claude_cost_usd"]:.6f}',
                f'{row["openai_cost_usd"]:.6f}',
                str(row["exact_match"]).lower(),
                row["word_delta"],
            ]
        )
    return output.getvalue()


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the same 10 prompts across vendors.")
    args = parser.parse_args()
    rows = compare()
    print(render_table(rows), end="")
    print(f"prompts={len(rows)} exact_matches={sum(row['exact_match'] for row in rows)}")


if __name__ == "__main__":
    main()
