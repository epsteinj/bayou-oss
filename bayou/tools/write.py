"""write tool: write or overwrite a file."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bayou.tools.registry import Tool


def _run(args: dict[str, Any]) -> str:
    path = Path(args["path"]).expanduser()
    content = args["content"]

    parent = path.parent
    if not parent.exists():
        parent.mkdir(parents=True, exist_ok=True)

    existed = path.exists()
    try:
        path.write_text(content)
    except Exception as e:
        return f"ERROR: could not write {path}: {e}"

    size = path.stat().st_size
    verb = "overwrote" if existed else "created"
    return f"{verb} {path} ({size} bytes)"


WRITE = Tool(
    name="write",
    description=(
        "Write content to a file. Creates parent directories as needed. If "
        "the file exists it is OVERWRITTEN — prefer edit for partial updates."
    ),
    parameters={
        "type": "object",
        "properties": {
            "path": {"type": "string", "description": "Absolute or tilde-prefixed path."},
            "content": {"type": "string", "description": "Full file contents to write."},
        },
        "required": ["path", "content"],
    },
    execute=_run,
    is_destructive=True,
)
