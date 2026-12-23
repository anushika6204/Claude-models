from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, TypeVar

import anthropic
import openai

T = TypeVar("T")

DEFAULT_TIMEOUT_SECONDS = 30.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_MAX_INPUT_TOKENS = 32_000
MAX_OUTPUT_CHARS = 50_000
CLAUDE_MODEL = "claude-sonnet-4-20250514"
OPENAI_MODEL = "gpt-4o-mini"

# Rates are USD per million tokens. Recheck vendor pricing before interpreting a live run.
CLAUDE_INPUT_USD_PER_MILLION = 3.00
CLAUDE_OUTPUT_USD_PER_MILLION = 15.00
OPENAI_INPUT_USD_PER_MILLION = 0.15
OPENAI_OUTPUT_USD_PER_MILLION = 0.60

TRANSIENT_ERRORS = (
    anthropic.APIConnectionError,
    anthropic.APITimeoutError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
    openai.APIConnectionError,
    openai.APITimeoutError,
    openai.RateLimitError,
    openai.InternalServerError,
    TimeoutError,
    ConnectionError,
)


class BudgetExceededError(ValueError):
    """Raised when a request exceeds the configured input-token budget."""


class InvalidModelOutputError(ValueError):
    """Raised when a response is missing or fails basic output validation."""


class HopLimitError(RuntimeError):
    """Raised when a tool loop reaches its configured iteration limit."""


class StopReasonError(RuntimeError):
    """Raised when a model stops in a state the caller cannot accept."""


class DocumentSizeError(ValueError):
    """Raised when a long-context document misses the required size range."""


@dataclass(frozen=True)
class ModelResult:
    text: str
    input_tokens: int
    output_tokens: int
    latency_seconds: float
    cost_usd: float


class JsonlTrace:
    """Append metadata-only structured events; prompt and document contents are excluded."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, event: str, **fields: Any) -> None:
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event": event,
            **fields,
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True, ensure_ascii=True) + "\n")


def create_anthropic_client(timeout: float = DEFAULT_TIMEOUT_SECONDS) -> anthropic.Anthropic:
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        raise RuntimeError("ANTHROPIC_API_KEY is required in the environment.")
    return anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=0)


def create_openai_client(timeout: float = DEFAULT_TIMEOUT_SECONDS) -> openai.OpenAI:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is required in the environment.")
    return openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=0)


def estimate_tokens(text: str) -> int:
    """Conservative UTF-8 byte estimate plus room for message/schema overhead."""
    return len(text.encode("utf-8")) + 512


def enforce_estimated_budget(
    text: str,
    max_input_tokens: int,
    trace: JsonlTrace,
    task: str,
) -> int:
    estimate = estimate_tokens(text)
    if estimate > max_input_tokens:
        trace.write(
            "budget_rejected",
            task=task,
            estimated_input_tokens=estimate,
            max_input_tokens=max_input_tokens,
        )
        raise BudgetExceededError(
            f"Estimated input ({estimate} tokens) exceeds budget ({max_input_tokens})."
        )
    return estimate


def model_call(
    call: Callable[[], T],
    *,
    trace: JsonlTrace,
    vendor: str,
    model: str,
    operation: str,
    max_attempts: int = DEFAULT_MAX_RETRIES,
    base_delay_seconds: float = 0.5,
) -> T:
    if max_attempts < 1:
        raise ValueError("max_attempts must be at least 1.")
    started = time.perf_counter()
    trace.write(
        "model_call",
        vendor=vendor,
        model=model,
        operation=operation,
        status="started",
    )
    succeeded = False
    try:
        for attempt in range(1, max_attempts + 1):
            try:
                result = call()
                succeeded = True
                return result
            except TRANSIENT_ERRORS as error:
                if isinstance(
                    error,
                    (
                        anthropic.APITimeoutError,
                        openai.APITimeoutError,
                        TimeoutError,
                    ),
                ):
                    trace.write(
                        "timeout_fired",
                        vendor=vendor,
                        operation=operation,
                        attempt=attempt,
                        error_type=type(error).__name__,
                    )
                if attempt == max_attempts:
                    trace.write(
                        "retry_exhausted",
                        vendor=vendor,
                        operation=operation,
                        attempts=attempt,
                        error_type=type(error).__name__,
                    )
                    raise
                delay = min(base_delay_seconds * (2 ** (attempt - 1)), 8.0)
                trace.write(
                    "retry",
                    vendor=vendor,
                    operation=operation,
                    attempt=attempt,
                    next_delay_seconds=delay,
                    error_type=type(error).__name__,
                )
                time.sleep(delay)
    finally:
        trace.write(
            "model_call",
            vendor=vendor,
            model=model,
            operation=operation,
            status="success" if succeeded else "failed",
            latency_seconds=round(time.perf_counter() - started, 6),
        )
    raise RuntimeError("Model call ended without a result.")


def validate_text(text: str) -> str:
    clean_text = text.strip()
    if not clean_text:
        raise InvalidModelOutputError("Model returned no usable text.")
    if len(clean_text) > MAX_OUTPUT_CHARS:
        raise InvalidModelOutputError(
            f"Model output exceeds the {MAX_OUTPUT_CHARS}-character validation limit."
        )
    return clean_text


def validate_traced_text(text: str, trace: JsonlTrace, task: str) -> str:
    try:
        return validate_text(text)
    except InvalidModelOutputError as error:
        trace.write("output_quarantined", task=task, reason=str(error))
        raise


def anthropic_text(response: Any) -> str:
    return "".join(
        block.text
        for block in response.content
        if getattr(block, "type", None) == "text"
    )


def require_end_turn(
    response: Any, trace: JsonlTrace | None = None, task: str = "model"
) -> str:
    reason = getattr(response, "stop_reason", None)
    if reason != "end_turn":
        raise StopReasonError(f"Expected end_turn; model stopped with {reason!r}.")
    text = anthropic_text(response)
    return validate_traced_text(text, trace, task) if trace else validate_text(text)


def usage_counts(usage: Any) -> tuple[int, int]:
    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        raise InvalidModelOutputError("Model response did not include valid token usage.")
    if input_tokens < 0 or output_tokens < 0:
        raise InvalidModelOutputError("Model response contained negative token usage.")
    return input_tokens, output_tokens


def openai_usage_counts(usage: Any) -> tuple[int, int]:
    input_tokens = getattr(usage, "prompt_tokens", None)
    output_tokens = getattr(usage, "completion_tokens", None)
    if not isinstance(input_tokens, int) or not isinstance(output_tokens, int):
        raise InvalidModelOutputError("OpenAI response did not include valid token usage.")
    if input_tokens < 0 or output_tokens < 0:
        raise InvalidModelOutputError("OpenAI response contained negative token usage.")
    return input_tokens, output_tokens


def calculate_cost(
    input_tokens: int,
    output_tokens: int,
    input_rate: float,
    output_rate: float,
) -> float:
    return (
        input_tokens * input_rate + output_tokens * output_rate
    ) / 1_000_000


def print_json(value: Any) -> None:
    print(json.dumps(value, indent=2, sort_keys=True))
