"""glob tool: fast file-pattern matching."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from bayou.tools.registry import Tool


def _run(args: dict[str, Any]) -> str:
    pattern = args["pattern"]
    path = Path(args.get("path", ".")).expanduser()
    if not path.exists() or not path.is_dir():
        return f"ERROR: {path} is not a directory"
    limit = int(args.get("limit", 200))

    # Sort by mtime descending so most-recently-modified hits come first —
    # usually the most relevant for "what files match X" questions.
    try:
        matches = list(path.rglob(pattern))
    except OSError as e:
        return f"ERROR: glob failed: {e}"
    matches.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True)
    matches = matches[:limit]

    if not matches:
        return f"(no matches for {pattern!r} in {path})"

    base = path.resolve()
    rows = []
    for m in matches:
        try:
            rel = m.relative_to(base)
        except ValueError:
            rel = m
        rows.append(str(rel))
    suffix = ""
    if len(matches) == limit:
        suffix = f"\n[showing first {limit}; raise --limit if needed]"
    return "\n".join(rows) + suffix


GLOB = Tool(
    name="glob",
    description=(
        "Match file paths against a glob pattern (e.g. '**/*.py', 'src/**/foo*'). "
        "Returns paths relative to `path` (default cwd), sorted newest-modified first. "
        "Use this instead of `bash 'find ...'` for speed and consistency."
    ),
    parameters={
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Glob pattern. '**/' for recursive across subdirs.",
            },
            "path": {"type": "string", "default": "."},
            "limit": {"type": "integer", "default": 200},
        },
        "required": ["pattern"],
    },
    execute=_run,
)
