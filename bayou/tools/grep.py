"""grep tool: ripgrep-backed search (falls back to grep if rg not installed)."""

from __future__ import annotations

import shutil
import subprocess
from typing import Any

from bayou.tools.registry import Tool


MAX_OUTPUT = 200_000


def _run(args: dict[str, Any]) -> str:
    pattern = args["pattern"]
    path = args.get("path", ".")
    case_insensitive = bool(args.get("case_insensitive", False))
    file_glob = args.get("glob")
    max_count = int(args.get("max_count", 200))

    rg = shutil.which("rg")
    if rg:
        cmd = [rg, "--line-number", "--no-heading"]
        if case_insensitive:
            cmd.append("-i")
        if file_glob:
            cmd.extend(["-g", file_glob])
        cmd.extend(["--max-count", str(max_count), pattern, path])
    else:
        # Fallback grep
        cmd = ["grep", "-rn"]
        if case_insensitive:
            cmd.append("-i")
        if file_glob:
            cmd.extend(["--include", file_glob])
        cmd.extend([pattern, path])

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except FileNotFoundError:
        return "ERROR: neither rg nor grep found on $PATH"
    except subprocess.TimeoutExpired:
        return "ERROR: grep timed out after 60s"

    out = result.stdout
    if not out.strip():
        return f"(no matches for {pattern!r} in {path})"
    if len(out) > MAX_OUTPUT:
        out = out[:MAX_OUTPUT] + "\n[output truncated]"
    return out


GREP = Tool(
    name="grep",
    description=(
        "USE THIS WHEN: you need to find code, find a definition, or find "
        "files containing a specific symbol/string. ALWAYS use this before "
        "claiming code does or doesn't do something — don't guess from "
        "memory. Returns 'file:line:content' matches. Scope with glob (e.g. "
        "'*.py') to make searches fast and focused."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {"type": "string", "description": "Regex pattern (PCRE-style for rg)."},
            "path": {"type": "string", "default": "."},
            "case_insensitive": {"type": "boolean", "default": False},
            "glob": {"type": "string", "description": "Glob filter, e.g. '*.py'."},
            "max_count": {
                "type": "integer",
                "description": "Max matches per file.",
                "default": 200,
            },
        },
        "required": ["pattern"],
    },
    execute=_run,
)
