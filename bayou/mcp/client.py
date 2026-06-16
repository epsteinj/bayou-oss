"""Sync wrapper around the async MCP SDK.

Each MCPServer owns:
  - a background thread running a private asyncio event loop
  - a stdio_client + ClientSession kept alive on that loop
  - a sync API (start, list_tools, call_tool, stop) that posts coroutines to
    the loop via run_coroutine_threadsafe and blocks on the returned future

This lets us keep the MCP connection persistent (one process per server, not
one-shot per call) while exposing it through bayou's existing synchronous
Tool.execute interface.
"""

from __future__ import annotations

import asyncio
import os
import threading
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from bayou.mcp.config import MCPServerConfig


CONNECT_TIMEOUT_S = 30
CALL_TIMEOUT_S = 120


@dataclass
class MCPToolInfo:
    """Tool metadata reported by an MCP server."""
    server_name: str
    name: str  # raw name as the server reports it
    description: str
    input_schema: dict[str, Any]

    @property
    def namespaced(self) -> str:
        """Final name exposed to the model — collisions avoided across servers."""
        return f"mcp__{self.server_name}__{self.name}"


class MCPServer:
    """One MCP server, one persistent connection."""

    def __init__(self, config: MCPServerConfig):
        self.config = config
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._stdio_cm = None  # async context manager
        self._session_cm = None
        self._stdio_ctx_values = None  # (read, write) streams
        self._connected = False
        self._connect_err: BaseException | None = None
        self.tools: list[MCPToolInfo] = []

    # ---------- lifecycle ----------

    def start(self) -> None:
        """Spawn the event loop thread and complete an initialize handshake.
        Raises on connection failure."""
        ready = threading.Event()

        def _runner():
            loop = asyncio.new_event_loop()
            self._loop = loop
            asyncio.set_event_loop(loop)
            ready.set()
            loop.run_forever()

        self._thread = threading.Thread(target=_runner, daemon=True, name=f"mcp-{self.config.name}")
        self._thread.start()
        ready.wait()

        # Connect + list tools, blocking until done.
        future = asyncio.run_coroutine_threadsafe(self._connect_and_list(), self._loop)
        try:
            future.result(timeout=CONNECT_TIMEOUT_S)
        except Exception as e:
            self._connect_err = e
            self.stop()
            raise

    async def _connect_and_list(self) -> None:
        env = dict(os.environ)
        env.update(self.config.env)
        params = StdioServerParameters(
            command=self.config.command,
            args=self.config.args,
            env=env,
        )
        self._stdio_cm = stdio_client(params)
        self._stdio_ctx_values = await self._stdio_cm.__aenter__()
        read, write = self._stdio_ctx_values
        self._session_cm = ClientSession(read, write)
        self._session = await self._session_cm.__aenter__()
        await self._session.initialize()
        self._connected = True

        listed = await self._session.list_tools()
        self.tools = []
        for t in listed.tools:
            schema = (
                t.inputSchema
                if isinstance(t.inputSchema, dict)
                else {"type": "object"}
            )
            self.tools.append(
                MCPToolInfo(
                    server_name=self.config.name,
                    name=t.name,
                    description=t.description or "",
                    input_schema=schema,
                )
            )

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> str:
        """Synchronously call an MCP tool. Returns the result as text."""
        if not self._connected or self._loop is None or self._session is None:
            return f"ERROR: MCP server {self.config.name!r} not connected"
        future = asyncio.run_coroutine_threadsafe(
            self._call(tool_name, arguments), self._loop
        )
        try:
            return future.result(timeout=CALL_TIMEOUT_S)
        except Exception as e:
            return f"ERROR: MCP call failed: {type(e).__name__}: {e}"

    async def _call(self, tool_name: str, arguments: dict[str, Any]) -> str:
        result = await self._session.call_tool(tool_name, arguments)
        # result.content is a list of content parts (text, image, etc.).
        parts = []
        for c in result.content:
            t = getattr(c, "text", None)
            if t is not None:
                parts.append(t)
            else:
                # Image / unknown — render its type so the model sees something.
                parts.append(f"[{type(c).__name__} content omitted]")
        body = "\n".join(parts) if parts else "(empty result)"
        if getattr(result, "isError", False):
            return f"MCP TOOL ERROR:\n{body}"
        return body

    def stop(self) -> None:
        """Tear down the session and stop the event loop thread."""
        loop = self._loop
        if loop is not None and self._session_cm is not None:
            try:
                fut = asyncio.run_coroutine_threadsafe(self._async_cleanup(), loop)
                try:
                    fut.result(timeout=5)
                except Exception:
                    pass
            except Exception:
                pass
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if self._thread is not None:
            self._thread.join(timeout=5)
        self._loop = None
        self._thread = None
        self._session = None
        self._connected = False

    async def _async_cleanup(self) -> None:
        try:
            if self._session_cm is not None:
                await self._session_cm.__aexit__(None, None, None)
        except Exception:
            pass
        try:
            if self._stdio_cm is not None:
                await self._stdio_cm.__aexit__(None, None, None)
        except Exception:
            pass


class MCPRegistry:
    """Manages a set of MCPServer connections."""

    def __init__(self):
        self.servers: dict[str, MCPServer] = {}
        self._start_errors: dict[str, str] = {}

    def start_all(self, configs: list[MCPServerConfig]) -> None:
        for cfg in configs:
            if not cfg.enabled:
                continue
            server = MCPServer(cfg)
            try:
                server.start()
                self.servers[cfg.name] = server
            except Exception as e:
                self._start_errors[cfg.name] = f"{type(e).__name__}: {e}"

    def stop_all(self) -> None:
        for s in self.servers.values():
            try:
                s.stop()
            except Exception:
                pass
        self.servers.clear()

    def status(self) -> str:
        lines = []
        for name, server in self.servers.items():
            lines.append(f"  ✓ {name:<20} {len(server.tools)} tools")
        for name, err in self._start_errors.items():
            lines.append(f"  ✗ {name:<20} FAILED: {err}")
        if not lines:
            return "(no MCP servers configured)"
        return "\n".join(lines)

    def all_tools(self) -> list[MCPToolInfo]:
        out = []
        for s in self.servers.values():
            out.extend(s.tools)
        return out
