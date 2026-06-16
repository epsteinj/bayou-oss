"""/mcp — show MCP server status."""

from __future__ import annotations

from bayou.commands.registry import SlashCommand


def _run(app, arg: str) -> str | None:
    mcp = getattr(app, "mcp", None)
    if mcp is None:
        return "(MCP not initialized — no ~/.bayou/mcp.json or no servers)"
    return f"MCP servers:\n{mcp.status()}"


MCP = SlashCommand(
    name="mcp",
    description="Show status of connected MCP servers + their tool counts.",
    execute=_run,
)
