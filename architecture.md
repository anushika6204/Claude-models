# Architecture

## Boundaries

- `src/common.py` owns SDK client construction, environment-only API-key lookup,
  timeout and retry policy, token-budget helpers, response validation, cost
  arithmetic, and metadata-only JSONL tracing.
- `src/task1_sdk_setup.py` demonstrates the Anthropic Messages API with
  `system` at the top level.
- `src/task2_tool_use.py` executes validated `tool_use` blocks and appends
  corresponding `tool_result` blocks to the next user turn.
- `src/task3_stop_reasons.py` handles `end_turn`, `max_tokens`, and `tool_use`
  as distinct outcomes.
- `src/task4_long_context.py` uses Anthropic's token-count endpoint before
  allowing a document task to proceed, then reports actual usage, elapsed
  wall-clock time, and rate-based estimated cost.
- `src/task5_cross_vendor.py` sends the same ten prompts sequentially to both
  vendors and emits a comparison table with exact-match and word-count deltas.
- `tests/` uses injected fake SDK clients to verify request shapes and failure
  behavior without sending data to a vendor.
- `traces/` contains metadata-only offline examples. Real runs append traces to
  task-specific JSONL files in that folder.

## Request lifecycle and guardrails

1. A task validates local arguments and checks an estimated input budget (or
   calls Claude's tokenizer endpoint for the long-context task).
2. The task builds a client only when one was not injected. Client construction
   reads keys exclusively from `ANTHROPIC_API_KEY` or `OPENAI_API_KEY`; the SDK
   timeout is 30 seconds by default and SDK retries are disabled.
3. `model_call` performs at most three attempts. Only connection, timeout,
   rate-limit, and server errors are retried with capped exponential backoff.
   Every attempt outcome and retry is logged.
4. Each task handles stop reasons and validates model text before returning it.
   Tool names, IDs, and payload shapes are checked before execution.
5. Traces include vendor/model, operation, status, latency, token counts,
   cost, and tool metadata, but never prompt/document contents or API keys.

## Measurements and limits

Ordinary prompts use a conservative UTF-8 byte-count preflight estimate plus
512 tokens for message/schema overhead. This is a refusal guard, not a
replacement for vendor tokenization. Task 4 requires at least 100,000 counted input tokens and
defaults to a 180,000-token ceiling. Cost uses the per-million-token rates
declared in `src/common.py`; those rates are estimates and must be checked
against current vendor pricing before comparing invoices. Latency is measured
locally and is not a provider service-level metric.

## Data flow

`CLI -> task module -> common budget/trace/retry helpers -> vendor SDK`

Tool flow:

`assistant(tool_use) -> validate and execute locally -> user(tool_result) -> assistant`

The comparison is deliberately sequential to make prompt order and trace
interpretation deterministic. No credentials or source documents are included
in the checked-in traces or the generated report.
