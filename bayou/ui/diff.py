"""Colored diff renderer.

The `edit` tool returns its result as 'edited <path>: …\\n<unified diff>'.
This module detects that pattern and renders the diff with green/red
coloring, like git diff. Falls back to plain text if no diff present.
"""

from __future__ import annotations

from rich.console import Group, RenderableType
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text


def is_unified_diff(text: str) -> bool:
    return "\n+++ " in text and "\n--- " in text


def render_diff(text: str) -> RenderableType:
    """Color a unified diff: + lines green, - lines red, @@ lines cyan,
    headers magenta. Returns a rich renderable."""
    lines = text.splitlines()
    out = Text()
    for line in lines:
        if line.startswith("+++") or line.startswith("---"):
            out.append(line + "\n", style="magenta")
        elif line.startswith("@@"):
            out.append(line + "\n", style="cyan")
        elif line.startswith("+"):
            out.append(line + "\n", style="green")
        elif line.startswith("-"):
            out.append(line + "\n", style="red")
        else:
            out.append(line + "\n")
    return out


def split_edit_result(text: str) -> tuple[str, str | None]:
    """Given an edit tool result, return (summary_line, diff_text_or_None)."""
    if "\n--- " not in text:
        return text, None
    first, rest = text.split("\n", 1)
    if rest.startswith("--- "):
        return first, rest
    # If there's pre-diff content beyond just the summary line, find where
    # the diff actually starts.
    idx = rest.find("--- ")
    if idx == -1:
        return text, None
    return first + "\n" + rest[:idx].rstrip(), rest[idx:]
