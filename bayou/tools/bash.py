"""bash tool: run a shell command, capture stdout+stderr."""

from __future__ import annotations

import subprocess
from typing import Any

from bayou.tools.registry import Tool


MAX_OUTPUT_BYTES = 200_000


def _run(args: dict[str, Any]) -> str:
    command = args["command"]
    timeout = int(args.get("timeout", 30))
    try:
        result = subprocess.run(
            command,
            shell=True,
            capture_output=True,
            text=True,
            timeout=timeout,
            executable="/bin/zsh",
        )
    except subprocess.TimeoutExpired as e:
        return f"TIMEOUT after {timeout}s\nstdout (partial):\n{e.stdout or ''}\nstderr (partial):\n{e.stderr or ''}"

    out = result.stdout or ""
    err = result.stderr or ""
    if len(out) + len(err) > MAX_OUTPUT_BYTES:
        out = out[: MAX_OUTPUT_BYTES // 2]
        err = err[: MAX_OUTPUT_BYTES // 2]
        truncated = "\n[output truncated]"
    else:
        truncated = ""

    parts = []
    if out:
        parts.append(out)
    if err:
        parts.append(f"[stderr]\n{err}")
    parts.append(f"[exit {result.returncode}]")
    return "\n".join(parts) + truncated


BASH = Tool(
    name="bash",
    description=(
        "USE THIS WHEN: the user asks about runtime state, test/build "
        "results, git status, installed packages, environment variables, "
        "running processes, disk usage, or anything dynamic on the system. "
        "ALSO: when the user says 'run X' or 'check if Y'. Executes in zsh "
        "with stdout + stderr captured. Synchronous, default 30s timeout. "
        "For *reading files* prefer the `read` tool (cleaner output)."
    ),
    parameters={
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The shell command to execute.",
            },
            "timeout": {
                "type": "integer",
                "description": "Timeout in seconds (default 30, max 600).",
                "default": 30,
            },
        },
        "required": ["command"],
    },
    execute=_run,
    is_destructive=True,  # bash can do anything, so always confirm
)
