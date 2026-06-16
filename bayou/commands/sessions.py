"""/sessions — list available saved sessions."""

from __future__ import annotations

from bayou.commands.registry import SlashCommand
from bayou.config import SESSIONS_DIR
from bayou.conversation import list_sessions


def _run(app, arg: str) -> str | None:
    items = list_sessions(SESSIONS_DIR)
    if not items:
        return f"(no sessions in {SESSIONS_DIR})"
    lines = [f"sessions ({SESSIONS_DIR}):"]
    for path, header, n in items[:30]:
        sid = header.get("session_id", path.stem)
        lines.append(f"  {sid:<32} ({n} msg)")
    if len(items) > 30:
        lines.append(f"  … {len(items) - 30} more")
    return "\n".join(lines)


SESSIONS = SlashCommand(
    name="sessions",
    description="List saved sessions.",
    execute=_run,
)
