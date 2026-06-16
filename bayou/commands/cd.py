"""/cd <path> and /pwd — working directory awareness.

Changes the process cwd so subprocess (bash tool) inherits it, and so
relative paths in read/write/edit/ls/grep resolve where the user expects.
The dynamic system prompt picks up the new cwd on the next turn.
"""

from __future__ import annotations

import os
from pathlib import Path

from bayou.commands.registry import SlashCommand


def _cd(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        return f"usage: /cd <path>  (current: {os.getcwd()})"
    target = Path(arg).expanduser()
    if not target.is_absolute():
        target = (Path(os.getcwd()) / target).resolve()
    if not target.exists():
        return f"ERROR: no such directory: {target}"
    if not target.is_dir():
        return f"ERROR: not a directory: {target}"
    try:
        os.chdir(target)
    except OSError as e:
        return f"ERROR: chdir failed: {e}"
    return f"cwd → {target}"


def _pwd(app, arg: str) -> str | None:
    return os.getcwd()


CD = SlashCommand(
    name="cd",
    description="Change working directory.",
    usage="/cd <path>",
    execute=_cd,
)


PWD = SlashCommand(
    name="pwd",
    description="Show current working directory.",
    execute=_pwd,
)
