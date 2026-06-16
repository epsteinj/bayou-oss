"""/help — list available slash commands."""

from __future__ import annotations

from bayou.commands.registry import SlashCommand


def _run(app, arg: str) -> str | None:
    # Import here to avoid circular import.
    from bayou.commands.registry import default_registry
    reg = getattr(app, "_commands", None) or default_registry()
    lines = ["slash commands:"]
    for cmd in reg.list():
        lines.append(f"  /{cmd.name:<10} {cmd.description}")
        if cmd.usage:
            lines.append(f"             {cmd.usage}")
    return "\n".join(lines)


HELP = SlashCommand(
    name="help",
    description="List slash commands.",
    execute=_run,
)
