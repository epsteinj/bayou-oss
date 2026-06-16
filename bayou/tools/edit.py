"""edit tool: find/replace a unique string in a file."""

from __future__ import annotations

import difflib
from pathlib import Path
from typing import Any

from bayou.tools.registry import Tool


def _unified_diff(old: str, new: str, path: str, context: int = 3) -> str:
    """Return a unified diff string (without filename headers — caller adds them)."""
    diff = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"{path} (before)",
        tofile=f"{path} (after)",
        n=context,
    )
    return "".join(diff)


def _run(args: dict[str, Any]) -> str:
    path = Path(args["path"]).expanduser()
    old = args["old"]
    new = args["new"]
    replace_all = bool(args.get("replace_all", False))

    if not path.exists():
        return f"ERROR: file not found: {path}"
    try:
        text = path.read_text(errors="replace")
    except Exception as e:
        return f"ERROR: could not read {path}: {e}"

    count = text.count(old)
    if count == 0:
        return f"ERROR: old string not found in {path}"
    if count > 1 and not replace_all:
        return (
            f"ERROR: old string appears {count} times in {path}. "
            f"Either include more surrounding context to make it unique, "
            f"or set replace_all=true."
        )

    if replace_all:
        new_text = text.replace(old, new)
        replaced = count
    else:
        new_text = text.replace(old, new, 1)
        replaced = 1

    try:
        path.write_text(new_text)
    except Exception as e:
        return f"ERROR: could not write {path}: {e}"

    delta = len(new_text) - len(text)
    sign = "+" if delta >= 0 else ""
    diff = _unified_diff(text, new_text, str(path))
    header = f"edited {path}: {replaced} replacement(s), {sign}{delta} bytes"
    # Cap diff length so a huge edit doesn't blow context.
    if len(diff) > 8000:
        diff = diff[:8000] + "\n…[diff truncated]"
    return f"{header}\n{diff}" if diff else header


EDIT = Tool(
    name="edit",
    description=(
        "Replace a string in a file. By default the old string must appear "
        "exactly once (otherwise pass replace_all=true or include more "
        "context). Preserves indentation as written. Use this rather than "
        "write for partial file changes."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string"},
            "old": {"type": "string", "description": "Exact string to find."},
            "new": {"type": "string", "description": "Replacement string."},
            "replace_all": {
                "type": "boolean",
                "description": "Replace every occurrence instead of requiring uniqueness.",
                "default": False,
            },
        },
        "required": ["path", "old", "new"],
    },
    execute=_run,
    is_destructive=True,
)
