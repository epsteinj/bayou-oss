"""ls tool: directory listing."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bayou.tools.registry import Tool


def _run(args: dict[str, Any]) -> str:
    path = Path(args.get("path", ".")).expanduser()
    if not path.exists():
        return f"ERROR: not found: {path}"
    if not path.is_dir():
        return f"ERROR: not a directory: {path}"

    show_hidden = bool(args.get("hidden", False))
    entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
    rows = []
    for p in entries:
        if not show_hidden and p.name.startswith("."):
            continue
        kind = "dir" if p.is_dir() else "file"
        try:
            sz = p.stat().st_size if p.is_file() else None
        except OSError:
            sz = None
        sz_str = f"{sz:>10}" if sz is not None else " " * 10
        suffix = "/" if p.is_dir() else ""
        rows.append(f"{kind:<4} {sz_str} {p.name}{suffix}")

    if not rows:
        return f"(empty: {path})"
    return "\n".join(rows)


LS = Tool(
    name="ls",
    description="List the contents of a directory. Returns kind / size / name. Hidden files are skipped unless hidden=true.",
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "default": "."},
            "hidden": {"type": "boolean", "default": False},
        },
    },
    execute=_run,
)
