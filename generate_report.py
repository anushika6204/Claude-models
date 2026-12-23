from __future__ import annotations

import argparse
from datetime import date
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


def build_report(output_path: Path) -> None:
    styles = getSampleStyleSheet()
    styles.add(
        ParagraphStyle(
            name="ReportTitle",
            parent=styles["Title"],
            alignment=TA_CENTER,
            textColor=colors.HexColor("#17365D"),
            spaceAfter=16,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SectionHeading",
            parent=styles["Heading2"],
            textColor=colors.HexColor("#17365D"),
            spaceBefore=12,
            spaceAfter=6,
        )
    )
    styles.add(
        ParagraphStyle(
            name="SmallBody",
            parent=styles["BodyText"],
            fontSize=9,
            leading=12,
            spaceAfter=7,
        )
    )

    def paragraph(text: str, style: str = "SmallBody") -> Paragraph:
        return Paragraph(escape(text), styles[style])

    document = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        rightMargin=0.7 * inch,
        leftMargin=0.7 * inch,
        topMargin=0.7 * inch,
        bottomMargin=0.65 * inch,
        title="Claude Models Practical Assessment Report",
        author="Assessment project",
    )
    elements = [
        paragraph("Claude Models: Practical Assessment Report", "ReportTitle"),
        paragraph(f"Implementation and verification report | {date.today().isoformat()}"),
        paragraph(
            "Scope: five executable tasks covering Anthropic SDK setup, tool use, stop "
            "reasons, a 100k-token long-context workflow, and a same-prompt Claude/OpenAI "
            "comparison. The implementation uses the real vendor SDK interfaces; automated "
            "tests inject local fake clients and do not make network requests."
        ),
        paragraph("Executive summary", "SectionHeading"),
        paragraph(
            "The project is organized under src/ with shared operational controls in "
            "src/common.py. Every live client reads its API key from the environment and "
            "uses a 30-second request timeout. Transient connection, timeout, rate-limit, "
            "and server errors receive at most three attempts with capped exponential "
            "backoff. Tool loops have a configurable hard hop cap. Model output is checked "
            "before it is returned, and traces exclude prompt/document content and keys."
        ),
        paragraph("Implemented deliverables", "SectionHeading"),
    ]

    task_rows = [
        ["Task", "Implementation and verifiable behavior"],
        [
            "1 - SDK setup",
            "Anthropic messages.create receives system as a top-level parameter. "
            "The user message list contains no system-role entry.",
        ],
        [
            "2 - Tool use",
            "Validates word_count tool name, ID, and exact input shape; executes locally; "
            "sends a tool_result block in the next user turn; rejects hop exhaustion.",
        ],
        [
            "3 - Stop reasons",
            "Accepts validated end_turn output. max_tokens and tool_use are separately "
            "logged and rejected rather than returning partial text.",
        ],
        [
            "4 - Long context",
            "Calls Anthropic count_tokens before generation; requires at least 100,000 "
            "tokens and rejects inputs above the 180,000-token default. Reports actual "
            "usage, local latency, and a rate-based cost estimate.",
        ],
        [
            "5 - Vendor comparison",
            "Sequentially sends the same ten prompts to Claude Sonnet and OpenAI GPT-4o "
            "mini; emits per-prompt timing/cost, exact-match, and word-count deltas.",
        ],
    ]
    table = Table(
        [[paragraph(str(cell), "SmallBody") for cell in row] for row in task_rows],
        colWidths=[1.3 * inch, 5.7 * inch],
        repeatRows=1,
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9EAF7")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.HexColor("#17365D")),
                ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#9AAFC0")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    elements.extend([table, Spacer(1, 8), paragraph("Architecture and traceability", "SectionHeading")])
    elements.append(
        paragraph(
            "The flow is CLI to task module to shared budget/trace/retry helpers to the SDK. "
            "Anthropic tool flow is assistant tool_use, local validation and execution, "
            "user tool_result, then a follow-up assistant response. JSONL events record "
            "call lifecycle, retry/timeout events, stop reasons, tool metadata, and "
            "measurements. The checked-in traces are labeled offline_fixture and must not "
            "be interpreted as actual vendor responses."
        )
    )
    elements.append(
        paragraph(
            "Token budgets for ordinary tasks use a conservative UTF-8 byte-count "
            "preflight estimate plus fixed message/schema overhead; Task 4 uses Claude's "
            "token-count endpoint. A token budget rejection "
            "is logged before generation. Tool execution and final text both have explicit "
            "validation. Invalid output is quarantined and an exception is raised."
        )
    )
    elements.extend([PageBreak(), paragraph("Verification results", "SectionHeading")])

    results_path = Path("tests") / "pytest_output.txt"
    if results_path.exists():
        raw_results = results_path.read_bytes()
        encoding = (
            "utf-16"
            if raw_results.startswith((b"\xff\xfe", b"\xfe\xff"))
            else "utf-8-sig"
        )
        test_output = raw_results.decode(encoding).strip()
    else:
        test_output = "Automated tests have not yet been recorded. Run python -m pytest -q."
    elements.append(paragraph("Automated test output", "SectionHeading"))
    elements.append(paragraph(test_output))
    elements.append(
        paragraph(
            "Coverage includes successful SDK request assembly, the top-level system "
            "parameter, tool-result continuation, hop-limit failure, end_turn acceptance, "
            "max_tokens/tool_use rejection, long-context size and budget refusal, "
            "measurement reporting, ten-prompt vendor comparison, and empty-output "
            "quarantine."
        )
    )

    elements.extend(
        [
            paragraph("Measurement status and interpretation", "SectionHeading"),
            paragraph(
                "No live Anthropic or OpenAI calls were made while producing this report. "
                "Therefore this submission does not invent provider latency, long-document "
                "cost, or vendor output differences. With valid environment keys and a "
                "document counting to at least 100,000 input tokens, Task 4 reports actual "
                "response usage and wall-clock latency. Task 5 runs all ten live prompts "
                "and prints a tab-separated comparison. Retain the resulting traces and "
                "table as the live measurement evidence."
            ),
            paragraph(
                "Cost calculations use declared USD-per-million-token constants: Claude "
                "input $3.00/output $15.00; OpenAI GPT-4o mini input $0.15/output $0.60. "
                "These are reporting assumptions, not a billing guarantee; verify current "
                "vendor rates, caching, and account-specific pricing before drawing cost "
                "conclusions."
            ),
            paragraph("Runbook", "SectionHeading"),
            paragraph(
                "Install exact dependencies with python -m pip install -r requirements.txt. "
                "Run tests with python -m pytest -q. Set ANTHROPIC_API_KEY and, for Task 5, "
                "OPENAI_API_KEY in the process environment. Run individual tasks using "
                "python -m src.task1_sdk_setup, src.task2_tool_use, src.task3_stop_reasons, "
                "src.task4_long_context, and src.task5_cross_vendor. Regenerate this PDF "
                "with python generate_report.py."
            ),
            paragraph("Risk and reproducibility notes", "SectionHeading"),
            paragraph(
                "SDK calls are bounded by configured timeouts and retries, but real service "
                "availability, provider-specific rate limits, model revisions, and current "
                "pricing remain external. Mock tests prove local request/control-flow "
                "behavior and are intentionally not presented as evidence that a vendor "
                "accepted a credential or processed a 100k-token document. The report and "
                "sample traces contain no secrets or personal document data."
            ),
        ]
    )

    def footer(canvas, _document):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#52616B"))
        canvas.drawString(0.7 * inch, 0.35 * inch, "Claude Models Practical Assessment")
        canvas.drawRightString(7.8 * inch, 0.35 * inch, f"Page {_document.page}")
        canvas.restoreState()

    document.build(elements, onFirstPage=footer, onLaterPages=footer)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the detailed assessment PDF report.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("assessment_report.pdf"),
        help="Output PDF path (default: assessment_report.pdf).",
    )
    args = parser.parse_args()
    build_report(args.output)
    print(f"Report written to {args.output}")


if __name__ == "__main__":
    main()
