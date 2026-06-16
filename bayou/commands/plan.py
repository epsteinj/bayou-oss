"""/plan — toggle read-only plan mode.

In plan mode, every tool with is_destructive=True is auto-rejected with a
message telling the model to investigate and propose a plan instead. Use
this for "what would you do?" prompts before committing to changes.

  /plan         → toggle on/off
  /plan status  → show whether currently on
"""

from __future__ import annotations

from bayou.commands.registry import SlashCommand


PLAN_MODE_SUFFIX = (
    "\n\nYOU ARE CURRENTLY IN PLAN MODE: tools that modify state (bash, "
    "write, edit) are blocked. Use read, grep, ls to investigate, then "
    "present a concrete plan in plain text and wait for the user to either "
    "exit plan mode or refine the plan. Do not call destructive tools."
)


def _run(app, arg: str) -> str | None:
    arg = arg.strip().lower()
    if arg == "status":
        return f"plan mode: {'ON' if app.plan_mode else 'OFF'}"
    # Toggle
    app.plan_mode = not app.plan_mode
    state = "ON — destructive tools will be blocked" if app.plan_mode else "OFF — destructive tools allowed (with normal approval)"
    return f"plan mode: {state}"


PLAN = SlashCommand(
    name="plan",
    description="Toggle plan mode: read-only investigation, no bash/write/edit.",
    usage="/plan [status]",
    execute=_run,
)
