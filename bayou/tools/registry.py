"""Tool interface + a small registry.

A Tool has:
  - a name (matches what the model emits in <tool_call>)
  - a description
  - a JSON-schema-style parameter spec
  - a callable that receives validated arguments and an optional context

The registry exposes the schema list in OpenAI's function-calling format,
which Qwen3's chat template understands via apply_chat_template(tools=...).

ToolContext carries app-level state (the App ref, in practice) so tools
like Agent and ask_user can spawn subagents or prompt the user. Most
tools ignore it.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass, field
from typing import Any, Callable, Optional


@dataclass
class ToolContext:
    """Minimal context passed to tool.execute. Holds the App reference so
    tools that need it (Agent, ask_user) can reach the backend / renderer /
    other tools."""
    app: Any  # forward-ref to bayou.app.App, avoid circular import


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    execute: Callable[..., str]
    is_destructive: bool = False  # if True, approval gate kicks in
    # Per-tool model-facing result cap (chars). None → use the App default;
    # 0 → the tool bounds its own output, skip truncation entirely.
    max_result_chars: int | None = None
    # True → side-effect-free; safe to run concurrently with other such tools.
    parallel_safe: bool = False

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def run(self, args: dict[str, Any], ctx: ToolContext | None = None) -> str:
        """Invoke execute with an optional ToolContext, passing it only if
        the underlying callable's signature accepts it. This lets simple
        tools stay as `def _run(args) -> str` while context-aware tools
        declare `def _run(args, ctx) -> str`."""
        sig = inspect.signature(self.execute)
        params = sig.parameters
        if "ctx" in params or len(params) >= 2:
            return self.execute(args, ctx)
        return self.execute(args)


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def list(self) -> list[Tool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        """Return all tools' schemas in OpenAI function-calling format."""
        return [t.to_openai_schema() for t in self._tools.values()]


def default_registry() -> ToolRegistry:
    """Construct a registry pre-populated with built-in tools."""
    from bayou.tools.bash import BASH
    from bayou.tools.read import READ
    from bayou.tools.write import WRITE
    from bayou.tools.edit import EDIT
    from bayou.tools.ls import LS
    from bayou.tools.grep import GREP
    from bayou.tools.glob import GLOB
    from bayou.tools.web_fetch import WEB_FETCH
    from bayou.tools.web_search import WEB_SEARCH
    from bayou.tools.tasks_tools import TASK_CREATE, TASK_UPDATE, TASK_LIST
    from bayou.tools.agent_tool import AGENT
    from bayou.tools.ask_user import ASK_USER

    # Side-effect-free readers are safe to execute concurrently within a turn.
    parallel_safe = {"read", "ls", "grep", "glob", "web_fetch", "web_search"}
    r = ToolRegistry()
    for t in (
        BASH, READ, WRITE, EDIT, LS, GREP, GLOB, WEB_FETCH, WEB_SEARCH,
        TASK_CREATE, TASK_UPDATE, TASK_LIST,
        AGENT, ASK_USER,
    ):
        if t.name in parallel_safe:
            t.parallel_safe = True
        r.register(t)
    return r
