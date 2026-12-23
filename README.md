# Claude Models: practical implementation

Five runnable Python tasks implement Anthropic SDK setup, tool use, stop-reason
handling, a measured 100k-token document workflow, and a ten-prompt Claude /
OpenAI comparison. The code uses the real vendor SDK APIs; tests use injected
fake clients and never call external APIs.

## Setup

Python 3.10+ is required. From this project folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
$env:ANTHROPIC_API_KEY = "your-key"
$env:OPENAI_API_KEY = "your-key"
```

Set only the key for the vendor being used. Keys are read from the process
environment and are never accepted as command-line arguments.

## Run each task

```powershell
python -m src.task1_sdk_setup "Explain a hash table briefly."
python -m src.task2_tool_use "Count the words in: red green blue"
python -m src.task3_stop_reasons "Give one sentence about retries."
python -m src.task4_long_context .\document.txt
python -m src.task5_cross_vendor
```

Task 4 requires the supplied document plus instruction to count to at least
100,000 input tokens. The default ceiling is 180,000; tune it with
`--max-input-tokens`. Its output reports actual input/output token counts,
elapsed seconds, and rate-based estimated USD cost. Task 5 emits one row per
prompt with latency, cost, exact-match, and word-count difference metrics.
Pricing constants are documented in `src/common.py` and should be refreshed
before financial use.

## Tests and evidence

```powershell
python -m pytest -q
```

The suite covers success and rejection/failure paths for all five tasks,
including the system parameter location, tool-result continuation, stop
reasons, long-context threshold/budget, and ten-prompt comparison. Run output
is recorded in [tests/pytest_output.txt](./tests/pytest_output.txt) and in the
submission report after verification. The verified output is `15 passed`.
Checked-in
`traces/*.jsonl` files are clearly marked offline fixtures, not claimed live
vendor calls. Live runs append structured, content-redacted traces to the same
task-specific files. Budget rejection, retry exhaustion, hop-limit, and
validated-output outcomes have explicit trace events.

The project does not include a 100k-token private document or API keys. Thus
no live 100k-token latency/cost or live cross-vendor output is claimed here;
the supplied command produces those measured values when credentials and an
eligible document are provided.

## Reflection

This implementation separates vendor-specific request shapes from shared
operational controls. That made the Claude system prompt distinction and
tool-use continuation explicit without disguising them behind a generic chat
abstraction. The tool loop validates the model's selected function and its
arguments before execution, then returns results using Anthropic's required
tool-result block format. Stop reasons are treated as control flow rather than
as presentation details: a token cap or unsupported tool request cannot
silently become a successful answer.

The long-context path uses the provider token-count endpoint because a local
character heuristic is not sufficient evidence for a 100k-token requirement.
It refuses undersized and over-budget documents before generation and reports
actual response usage, wall-clock latency, and a transparent rate-based cost
estimate. The ten-prompt comparison records measurable output differences
instead of treating stylistic judgments as facts. Structured traces preserve
call lifecycle and measurement metadata while intentionally excluding prompt,
document, and key contents.

All tests run offline with injected clients, which makes failures reproducible
and keeps credentials out of the test process. A successful offline suite
proves request assembly and guard behavior, not vendor availability,
production tokenization, or current pricing. For those claims, run the live
commands with current environment credentials and a suitable document, retain
the JSONL traces, and verify vendor pricing before using the reported cost in
any financial comparison.

The result also depends on keeping each measurement's meaning narrow. The
long-context latency includes both token counting and generation, while its
cost covers the generation usage reported by Claude. The cross-vendor timings
are observed sequentially, so network load or time-of-day can affect them;
repeating runs and comparing medians would be more informative than a single
sample. Exact text match is a reproducible metric but does not establish that
one answer is more useful or correct. For that reason, the table retains both
outputs and supplements equality with a word-count delta rather than claiming
a subjective quality winner. If the benchmark prompts are changed, preserve
their order and record the revised set alongside the trace so later runs
remain comparable. The fixed model identifiers and declared prices make
results easier to interpret, but model aliases, SDK behavior, and vendor
pricing can change. This code deliberately exposes those assumptions in one
place instead of hiding them in an opaque score. After live execution, keep
the full output table and redacted trace together; they supply latency, token
usage, cost assumptions, model identity, retries, and stop outcomes needed to
reproduce the interpretation. Offline traces demonstrate schema only and
should never be presented as measured external service performance.
