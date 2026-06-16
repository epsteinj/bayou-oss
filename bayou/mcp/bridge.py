"""Wrap MCP-discovered tools as bayou Tools and register them.

Each MCP tool becomes a bayou Tool with name `mcp__<server>__<tool>`. Its
parameters come from the server's input_schema. Execution dispatches back
to the owning MCPServer.

MCP tools are treated as non-destructive by default — bayou doesn't have a
way to know whether a remote call mutates state. If you connect a server
that does mutations (file writes, API POSTs), use /deny mcp__<...> or run
with --auto-approve disabled (the default) so destructive tools without
explicit allowlisting still prompt.

NOTE: there's currently no auto-detection of destructive remote tools.
M7 (hooks) could add server-side hints to flag them.
"""

from __future__ import annotations

from bayou.mcp.client import MCPRegistry, MCPServer
from bayou.tools.registry import Tool, ToolRegistry


def register_mcp_tools(registry: ToolRegistry, mcp_registry: MCPRegistry) -> int:
    """Register every MCP tool into the bayou registry. Returns the count."""
    n = 0
    for server in mcp_registry.servers.values():
        for info in server.tools:
            tool = _wrap(server, info)
            registry.register(tool)
            n += 1
    return n


def _wrap(server: MCPServer, info) -> Tool:
    raw_name = info.name
    namespaced = info.namespaced

    def _exec(args: dict, ctx=None) -> str:
        return server.call_tool(raw_name, args)

    return Tool(
        name=namespaced,
        description=info.description or f"MCP tool from {server.config.name!r}",
        parameters=info.input_schema if isinstance(info.input_schema, dict) else {"type": "object"},
        execute=_exec,
        is_destructive=False,
    )
