"""Subagent spec + runner.

A SubAgent is a chat loop that shares the parent's Backend but has its own
Conversation, system prompt, and (restricted) tool set. The parent agent
spawns it via the `agent` tool; the subagent runs to completion (until it
emits a tool-free message), and the parent receives the final assistant
text as the tool result.

Why use subagents:
  - Parallelize: spawn multiple Explore subagents to grep different parts
    of a codebase in parallel (currently serial in this implementation;
    M5.5 could thread them).
  - Isolate context: a long file-search exploration doesn't pollute the
    parent's history.
  - Specialize: each subagent has its own system prompt + tool restrictions
    (e.g. Explore is read-only — no bash/write/edit).

Tradeoff: each subagent costs a model invocation on top of the parent,
so this only makes sense when the isolation / specialization is worth it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from bayou.conversation import Conversation, ToolCall, ToolResult
from bayou.tools.registry import ToolRegistry


@dataclass
class SubAgentSpec:
    """Static config for a subagent type."""
    name: str
    description: str
    system_prompt: str
    allowed_tools: tuple[str, ...]  # subset of tool names
    max_tokens_per_turn: int = 1024
    max_tool_loops: int = 12


# ---------- prompts ----------

EXPLORE_SYSTEM = (
    "You are an EXPLORE subagent — your job is read-only investigation of "
    "the file system to locate code, gather context, and answer the parent "
    "agent's specific question. You have only read/grep/glob/ls tools. "
    "Be thorough but efficient. End your turn with a clear summary of "
    "what you found, including exact file paths and line numbers when "
    "relevant. The parent agent will use your answer to act."
)

PLAN_SYSTEM = (
    "You are a PLAN subagent — design an implementation plan. You can "
    "read/grep/glob the codebase to ground the plan in reality, but you "
    "cannot modify state (no bash/write/edit). Produce a step-by-step "
    "plan with: (1) what changes, (2) which files, (3) order of operations, "
    "(4) risks and how to mitigate. Be concrete; cite files and functions."
)

GENERAL_SYSTEM = (
    "You are a general-purpose subagent. Use the tools available to you to "
    "complete the parent agent's request. Be self-sufficient: do not ask the "
    "user clarifying questions — the parent agent will iterate if needed. "
    "End your turn with a clear summary."
)


# ---------- specs ----------

SUBAGENT_SPECS: dict[str, SubAgentSpec] = {
    "Explore": SubAgentSpec(
        name="Explore",
        description=(
            "Read-only search agent for locating code. Use it to find files "
            "by pattern, grep for symbols/keywords, or answer 'where is X "
            "defined / which files reference Y'. Tools: read, grep, glob, ls."
        ),
        system_prompt=EXPLORE_SYSTEM,
        allowed_tools=("read", "grep", "glob", "ls"),
    ),
    "Plan": SubAgentSpec(
        name="Plan",
        description=(
            "Software-architect agent for designing implementation plans. "
            "Returns a step-by-step plan grounded in code reading. No "
            "modifications. Tools: read, grep, glob, ls."
        ),
        system_prompt=PLAN_SYSTEM,
        allowed_tools=("read", "grep", "glob", "ls"),
    ),
    "general-purpose": SubAgentSpec(
        name="general-purpose",
        description=(
            "General agent for any multi-step task. Has access to the full "
            "tool set including bash/write/edit (subject to parent's "
            "approval rules)."
        ),
        system_prompt=GENERAL_SYSTEM,
        allowed_tools=(
            "read", "grep", "glob", "ls", "bash", "write", "edit",
            "web_fetch", "web_search",
        ),
    ),
}


# ---------- runner ----------

class SubAgent:
    """Single-shot subagent runner. Shares backend + a filtered view of the
    tools with the parent App, but maintains its own Conversation."""

    def __init__(self, spec: SubAgentSpec, parent_app: Any):
        self.spec = spec
        self.parent = parent_app

    def _filtered_tools(self) -> ToolRegistry:
        full = self.parent.tools
        sub = ToolRegistry()
        for name in self.spec.allowed_tools:
            t = full.get(name)
            if t is not None:
                sub.register(t)
        return sub

    def run(self, prompt: str) -> str:
        """Execute the subagent against `prompt`, return its final text."""
        from bayou.tools import ToolContext  # avoid circular

        tools = self._filtered_tools()
        conv = Conversation(system=self.spec.system_prompt)
        conv.add_user(prompt)

        ctx = ToolContext(app=self.parent)
        full_text_final = ""

        for _ in range(self.spec.max_tool_loops):
            text_parts: list[str] = []
            tcs: list[ToolCall] = []
            for ev in self.parent.backend.stream(
                conv, tools.schemas(), max_tokens=self.spec.max_tokens_per_turn
            ):
                if ev.kind == "text":
                    text_parts.append(ev.text)
                elif ev.kind == "tool_call":
                    tcs.append(ToolCall.new(ev.tool_call["name"], ev.tool_call.get("arguments", {})))
                elif ev.kind == "end":
                    break

            full_text = "".join(text_parts)
            conv.add_assistant(full_text, tool_calls=tcs)
            full_text_final = full_text

            if not tcs:
                return full_text  # tool-free message → subagent done

            for tc in tcs:
                tool = tools.get(tc.name)
                if tool is None:
                    conv.add_tool_result(
                        ToolResult(
                            tool_call_id=tc.id,
                            name=tc.name,
                            content=f"ERROR: tool {tc.name!r} not allowed in {self.spec.name} subagent",
                            is_error=True,
                        )
                    )
                    continue
                try:
                    content = tool.run(tc.arguments, ctx)
                    conv.add_tool_result(ToolResult(tool_call_id=tc.id, name=tc.name, content=content))
                except Exception as e:
                    conv.add_tool_result(
                        ToolResult(
                            tool_call_id=tc.id,
                            name=tc.name,
                            content=f"TOOL CRASH: {type(e).__name__}: {e}",
                            is_error=True,
                        )
                    )

        return (
            full_text_final
            + f"\n\n[SUBAGENT hit max_tool_loops={self.spec.max_tool_loops}; "
            f"returning partial result]"
        )
