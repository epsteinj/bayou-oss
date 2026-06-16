"""read tool: read a file with optional offset/limit + line numbers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bayou.tools.registry import Tool


MAX_LINES_DEFAULT = 2000
MAX_LINE_LEN = 2000


def _run(args: dict[str, Any]) -> str:
    path = Path(args["path"]).expanduser()
    if not path.exists():
        return f"ERROR: file not found: {path}"
    if path.is_dir():
        return f"ERROR: is a directory (use ls): {path}"

    offset = int(args.get("offset", 1)) - 1  # 1-indexed external, 0-indexed internal
    if offset < 0:
        offset = 0
    limit = int(args.get("limit", MAX_LINES_DEFAULT))

    try:
        text = path.read_text(errors="replace")
    except Exception as e:
        return f"ERROR: could not read {path}: {e}"

    lines = text.splitlines()
    total = len(lines)
    selected = lines[offset : offset + limit]
    truncated_long = []
    out = []
    for i, line in enumerate(selected, start=offset + 1):
        if len(line) > MAX_LINE_LEN:
            line = line[:MAX_LINE_LEN] + "  …[line truncated]"
            truncated_long.append(i)
        out.append(f"{i:>6}\t{line}")
    suffix = []
    if offset + limit < total:
        suffix.append(f"[showing lines {offset+1}-{offset+len(selected)} of {total}]")
    if truncated_long:
        suffix.append(f"[long lines truncated at {len(truncated_long)} place(s)]")
    body = "\n".join(out)
    return body + ("\n" + "\n".join(suffix) if suffix else "")


READ = Tool(
    name="read",
    description=(
        "USE THIS WHEN: the user asks about the contents of a specific file, "
        "or you need to ground your answer in real file contents (instead of "
        "guessing). Returns lines with 1-indexed prefixes (cat -n style). "
        "Page large files with offset/limit. For finding files first, use "
        "glob or grep."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Path to the file. Tilde expansion supported."},
            "offset": {
                "type": "integer",
                "description": "1-indexed line to start reading from.",
                "default": 1,
            },
            "limit": {
                "type": "integer",
                "description": "Max lines to return.",
                "default": MAX_LINES_DEFAULT,
            },
        },
        "required": ["path"],
    },
    execute=_run,
)
