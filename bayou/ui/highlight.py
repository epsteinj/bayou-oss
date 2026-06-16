"""Map tool names + file paths to syntax-highlight languages."""

from __future__ import annotations

from pathlib import Path


EXT_TO_LANG = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".sh": "bash",
    ".zsh": "bash",
    ".bash": "bash",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".toml": "toml",
    ".md": "markdown",
    ".sql": "sql",
    ".html": "html",
    ".css": "css",
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".h": "c",
    ".hpp": "cpp",
    ".java": "java",
    ".kt": "kotlin",
    ".swift": "swift",
    ".lua": "lua",
    ".vim": "vim",
    ".scala": "scala",
    ".php": "php",
}


def language_for_path(p: str | Path) -> str | None:
    """Return a rich syntax language for a file path, or None."""
    suffix = Path(p).suffix.lower()
    return EXT_TO_LANG.get(suffix)


def language_for_tool_args(name: str, args: dict) -> str | None:
    """Best guess at language to highlight a tool's output with."""
    if name == "bash":
        return "bash"
    if name in ("read", "write", "edit"):
        return language_for_path(args.get("path", ""))
    if name == "grep":
        return language_for_path(args.get("glob", "")) or None
    return None
