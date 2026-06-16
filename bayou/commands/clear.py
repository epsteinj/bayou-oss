"""/clear — wipe conversation history (keep system prompt)."""

from __future__ import annotations

from bayou.commands.registry import SlashCommand
from bayou.conversation import Conversation


def _run(app, arg: str) -> str | None:
    sysprompt = app.options.system_prompt
    app.conv = Conversation(system=sysprompt)
    return "conversation cleared."


CLEAR = SlashCommand(
    name="clear",
    description="Wipe conversation history.",
    execute=_run,
)
