"""Destructive-op approval gate.

For tools marked is_destructive=True, prompt the user before executing.
Lets the user reply y/n/A (always-allow for this session)/q (cancel turn).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax


@dataclass
class ApprovalContext:
    """Carries per-session "always allow" decisions per tool name."""
    always_allow: set[str] = field(default_factory=set)
    deny_all: bool = False


def confirm_destructive(
    tool_name: str,
    args: dict[str, Any],
    ctx: ApprovalContext,
    console: Console | None = None,
) -> tuple[bool, bool]:
    """Returns (allow_this_one, cancel_whole_turn).

    A returns (True, False), y returns (True, False), n returns (False, False),
    q returns (False, True). 'A' adds to always_allow for the session.
    """
    if ctx.deny_all:
        return False, True
    if tool_name in ctx.always_allow:
        return True, False

    c = console or Console()
    body_lines = [f"tool: [bold cyan]{tool_name}[/bold cyan]"]
    for k, v in args.items():
        sv = repr(v)
        if len(sv) > 400:
            sv = sv[:400] + "…"
        body_lines.append(f"  [bold]{k}[/bold] = {sv}")
    c.print(Panel("\n".join(body_lines), title="confirm destructive action", border_style="yellow"))

    while True:
        try:
            choice = input("  [y]es / [n]o / [A]lways / [q]uit turn? ").strip()
        except EOFError:
            return False, True
        if not choice:
            choice = "n"
        c0 = choice[0].lower()
        if c0 == "y":
            return True, False
        if c0 == "a":
            ctx.always_allow.add(tool_name)
            return True, False
        if c0 == "n":
            return False, False
        if c0 == "q":
            return False, True
        c.print("[dim](unrecognized; please type y/n/A/q)[/dim]")
