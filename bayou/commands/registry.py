"""Slash command interface + registry.

A SlashCommand fires when the user types '/<name> [args...]' as input.
The command receives the App (so it can mutate state — swap models,
clear history, etc.) and the argument string.

Commands return None (continue normally) or a string message to display.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Protocol


@dataclass
class SlashCommand:
    name: str
    description: str
    execute: Callable[["AppLike", str], str | None]  # noqa: F821
    usage: str = ""


class AppLike(Protocol):
    """The subset of App that commands manipulate. Keeps the typing simple
    without dragging app.py into commands/.
    """
    backend: Any
    conv: Any
    renderer: Any
    options: Any


class CommandRegistry:
    def __init__(self) -> None:
        self._cmds: dict[str, SlashCommand] = {}

    def register(self, cmd: SlashCommand) -> None:
        self._cmds[cmd.name] = cmd

    def get(self, name: str) -> SlashCommand | None:
        return self._cmds.get(name)

    def list(self) -> list[SlashCommand]:
        return sorted(self._cmds.values(), key=lambda c: c.name)


def default_registry() -> CommandRegistry:
    from bayou.commands.model import MODEL
    from bayou.commands.help import HELP
    from bayou.commands.clear import CLEAR
    from bayou.commands.save import SAVE
    from bayou.commands.load import LOAD
    from bayou.commands.sessions import SESSIONS
    from bayou.commands.compact import COMPACT
    from bayou.commands.plan import PLAN
    from bayou.commands.cd import CD, PWD
    from bayou.commands.permissions import ALLOW, DENY, PERMISSIONS
    from bayou.commands.mcp_cmd import MCP
    from bayou.commands.skill import SKILL
    from bayou.commands.schedule import SCHEDULE, SCHEDULED, UNSCHEDULE
    from bayou.commands.verbose import VERBOSE

    r = CommandRegistry()
    for c in (
        MODEL, HELP, CLEAR, SAVE, LOAD, SESSIONS, COMPACT,
        PLAN, CD, PWD, ALLOW, DENY, PERMISSIONS,
        MCP, SKILL, SCHEDULE, SCHEDULED, UNSCHEDULE,
        VERBOSE,
    ):
        r.register(c)
    return r
