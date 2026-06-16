"""/load <name> — replace current conversation with a saved session."""

from __future__ import annotations

from pathlib import Path

from bayou.commands.registry import SlashCommand
from bayou.config import SESSIONS_DIR
from bayou.conversation import Conversation, load_session


def _run(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        return "usage: /load <name>  (use /sessions to list available)"

    name = arg if arg.endswith(".jsonl") else arg + ".jsonl"
    candidate = SESSIONS_DIR / name
    if not candidate.exists():
        # Allow direct path as fallback.
        p = Path(arg).expanduser()
        if p.exists():
            candidate = p
        else:
            return f"ERROR: no such session: {name}"

    try:
        header, conv = load_session(candidate)
    except Exception as e:
        return f"ERROR: could not parse session: {type(e).__name__}: {e}"

    # Replace conversation but keep the *current* system prompt — different
    # models may want different system prompts, and changing models can
    # outlive saved sessions.
    sysprompt = app.options.system_prompt
    new = Conversation(system=sysprompt)
    for m in conv.messages:
        if m.role == "system":
            continue
        new.messages.append(m)
    app.conv = new
    return f"loaded {candidate.name}  ({len(conv.messages)} messages restored)"


LOAD = SlashCommand(
    name="load",
    description="Replace conversation with a saved session.",
    usage="/load <name>",
    execute=_run,
)
