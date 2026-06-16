"""ask_user tool: pause and ask the user a structured multi-choice question.

The model emits a tool call with a question and a list of options. The
harness displays them, waits for the user to pick, returns the chosen
option text as the tool result. The "Other" escape hatch lets the user
type a free-form response.
"""

from __future__ import annotations

from typing import Any

from bayou.tools.registry import Tool, ToolContext


def _run(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
    if ctx is None or ctx.app is None:
        return "ERROR: ask_user needs App context"
    question = args.get("question", "")
    options = args.get("options") or []
    if not question:
        return "ERROR: question is required"
    if not options or not isinstance(options, list):
        return "ERROR: options must be a non-empty list"

    console = ctx.app.console
    console.print()
    console.print(f"[bold]{question}[/bold]")
    valid_indices = {}
    for i, opt in enumerate(options, start=1):
        if isinstance(opt, dict):
            label = opt.get("label", str(opt))
            desc = opt.get("description", "")
        else:
            label = str(opt)
            desc = ""
        valid_indices[str(i)] = label
        suffix = f"  — {desc}" if desc else ""
        console.print(f"  [cyan]{i}[/cyan]. {label}{suffix}")
    other_idx = str(len(options) + 1)
    valid_indices[other_idx] = "__other__"
    console.print(f"  [cyan]{other_idx}[/cyan]. Other (type a free-form response)")

    while True:
        try:
            raw = input("  pick a number: ").strip()
        except (EOFError, KeyboardInterrupt):
            return "USER CANCELLED THE QUESTION"
        if raw in valid_indices:
            choice = valid_indices[raw]
            if choice == "__other__":
                try:
                    free = input("  your response: ").strip()
                except (EOFError, KeyboardInterrupt):
                    return "USER CANCELLED THE QUESTION"
                return f"user answered (other): {free}"
            return f"user picked: {choice}"
        console.print("  [dim](invalid; try again)[/dim]")


ASK_USER = Tool(
    name="ask_user",
    description=(
        "Ask the user a multiple-choice question and wait for them to pick. "
        "Use sparingly — only when you genuinely cannot proceed without "
        "their input (e.g. ambiguous requirements). Options should be "
        "distinct, mutually exclusive, and short."
    ),
    parameters={
        "type": "object",
        "properties": {
            "question": {"type": "string"},
            "options": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "label": {"type": "string"},
                        "description": {"type": "string"},
                    },
                    "required": ["label"],
                },
                "minItems": 2,
                "maxItems": 6,
            },
        },
        "required": ["question", "options"],
    },
    execute=_run,
)
