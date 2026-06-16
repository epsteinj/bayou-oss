"""/verbose — toggle full tool-result rendering.

By default bayou hides tool result bodies (just shows the action + a
compact status line). Turn on /verbose to see raw outputs — useful for
debugging or when the agent's reasoning depends on details you want
to inspect.
"""

from __future__ import annotations

from bayou.commands.registry import SlashCommand


def _run(app, arg: str) -> str | None:
    arg = arg.strip().lower()
    if arg == "status":
        return f"verbose mode: {'ON' if app.renderer.verbose else 'OFF'}"
    if arg in ("on", "true", "1"):
        app.renderer.verbose = True
    elif arg in ("off", "false", "0"):
        app.renderer.verbose = False
    else:
        app.renderer.verbose = not app.renderer.verbose
    state = (
        "ON — tool results show full content"
        if app.renderer.verbose
        else "OFF — tool results show just a compact status"
    )
    return f"verbose: {state}"


VERBOSE = SlashCommand(
    name="verbose",
    description="Toggle showing full tool-result content (default off).",
    usage="/verbose [on|off|status]",
    execute=_run,
)
