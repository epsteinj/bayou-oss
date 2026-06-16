"""/save <name?> — write the current conversation as a named session."""

from __future__ import annotations

from pathlib import Path

from bayou.commands.registry import SlashCommand
from bayou.config import SESSIONS_DIR
from bayou.conversation import SessionWriter


def _run(app, arg: str) -> str | None:
    arg = arg.strip()
    name = arg if arg else "manual-save"
    if not name.endswith(".jsonl"):
        name = name + ".jsonl"
    path = SESSIONS_DIR / name
    if path.exists():
        # Don't overwrite — append a numeric suffix.
        stem = path.stem
        i = 2
        while (SESSIONS_DIR / f"{stem}-{i}.jsonl").exists():
            i += 1
        path = SESSIONS_DIR / f"{stem}-{i}.jsonl"

    header = {
        "session_id": path.stem,
        "system_prompt": app.options.system_prompt,
        "saved_from": "/save",
    }
    w = SessionWriter(path, header)
    try:
        for m in app.conv.messages:
            if m.role == "system":
                continue  # header carries the system prompt
            w.append(m)
    finally:
        w.close()
    return f"saved {path}  ({len(app.conv.messages)} messages)"


SAVE = SlashCommand(
    name="save",
    description="Write the current conversation to a named session file.",
    usage="/save <name>",
    execute=_run,
)
