"""agent tool: spawn a subagent to handle a focused task.

The model uses this when a subtask benefits from isolation (long search,
specialized prompt, or restricted tool set). The subagent shares the
parent's Backend so we don't load a second model.
"""

from __future__ import annotations

from typing import Any

from bayou.agents import SUBAGENT_SPECS, SubAgent
from bayou.tools.registry import Tool, ToolContext


def _build_description() -> str:
    lines = [
        "Spawn a subagent to handle a focused subtask. The subagent returns "
        "a single text answer. Available subagent_type values:",
        "",
    ]
    for name, spec in SUBAGENT_SPECS.items():
        lines.append(f"  {name}: {spec.description}")
    lines.append("")
    lines.append(
        "Use this when the subtask is large (long search, design a plan, "
        "complex multi-step exec) and benefits from isolated context. Pass "
        "a self-contained `prompt` because the subagent has none of the "
        "parent's conversation history."
    )
    return "\n".join(lines)


def _run(args: dict[str, Any], ctx: ToolContext | None = None) -> str:
    if ctx is None or ctx.app is None:
        return "ERROR: agent tool needs parent App context (internal wiring bug)"
    subagent_type = args.get("subagent_type", "general-purpose")
    prompt = args.get("prompt") or args.get("description") or ""
    if not prompt:
        return "ERROR: agent requires a non-empty `prompt`."
    spec = SUBAGENT_SPECS.get(subagent_type)
    if spec is None:
        return (
            f"ERROR: unknown subagent_type {subagent_type!r}. "
            f"Valid: {', '.join(SUBAGENT_SPECS.keys())}"
        )

    ctx.app.renderer.system(
        f"→ spawning subagent {spec.name!r} (tools={', '.join(spec.allowed_tools)})"
    )
    sub = SubAgent(spec, ctx.app)
    try:
        result = sub.run(prompt)
    except Exception as e:
        return f"SUBAGENT CRASH: {type(e).__name__}: {e}"
    ctx.app.renderer.system(f"← subagent {spec.name!r} returned ({len(result)} chars)")
    return result


AGENT = Tool(
    name="agent",
    description=_build_description(),
    parameters={
        "type": "object",
        "properties": {
            "subagent_type": {
                "type": "string",
                "enum": list(SUBAGENT_SPECS.keys()),
                "description": "Which subagent specialization to use.",
            },
            "prompt": {
                "type": "string",
                "description": "Self-contained task description. The subagent has no parent context.",
            },
            "description": {
                "type": "string",
                "description": "Optional short description shown in logs.",
            },
        },
        "required": ["subagent_type", "prompt"],
    },
    execute=_run,
)
