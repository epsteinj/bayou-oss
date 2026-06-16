"""Session persistence: append-only JSONL.

Each file in ~/.bayou/sessions/ is a single conversation. Lines are JSON
records — one per message — so we can autosave incrementally by appending
the latest message without rewriting the file.

Header line (first record) carries metadata: session id, created_at,
system prompt, model hint.

Subsequent lines are message records: role, content, optional tool_calls,
tool_call_id, name.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from bayou.conversation.state import Conversation, Message, ToolCall


HEADER_ROLE = "_header"


def new_session_id() -> str:
    return time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def _encode_message(m: Message) -> dict[str, Any]:
    rec: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        rec["tool_calls"] = [asdict(tc) for tc in m.tool_calls]
    if m.tool_call_id is not None:
        rec["tool_call_id"] = m.tool_call_id
    if m.name is not None:
        rec["name"] = m.name
    return rec


def _decode_message(rec: dict[str, Any]) -> Message:
    tool_calls = [
        ToolCall(id=tc["id"], name=tc["name"], arguments=tc["arguments"])
        for tc in rec.get("tool_calls", [])
    ]
    return Message(
        role=rec["role"],
        content=rec.get("content", ""),
        tool_calls=tool_calls,
        tool_call_id=rec.get("tool_call_id"),
        name=rec.get("name"),
    )


class SessionWriter:
    """Append-only writer. Open once per session, call append() per message,
    close() when done. Safe to crash mid-write (we flush after each line).
    """

    def __init__(self, path: Path, header: dict[str, Any]):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists()
        self._fh = path.open("a", encoding="utf-8")
        if new:
            hdr = {"role": HEADER_ROLE, **header}
            self._fh.write(json.dumps(hdr) + "\n")
            self._fh.flush()

    def append(self, m: Message) -> None:
        rec = _encode_message(m)
        self._fh.write(json.dumps(rec) + "\n")
        self._fh.flush()

    def close(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass


def load_session(path: Path) -> tuple[dict[str, Any], Conversation]:
    """Read a session file → (header, conversation)."""
    header: dict[str, Any] = {}
    conv = Conversation()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("role") == HEADER_ROLE:
                header = {k: v for k, v in rec.items() if k != "role"}
            else:
                conv.messages.append(_decode_message(rec))
    return header, conv


def list_sessions(sessions_dir: Path) -> list[tuple[Path, dict[str, Any], int]]:
    """Return (path, header, num_messages) for each .jsonl in sessions_dir,
    newest first."""
    out: list[tuple[Path, dict[str, Any], int]] = []
    if not sessions_dir.exists():
        return out
    for p in sorted(sessions_dir.glob("*.jsonl"), key=lambda x: x.stat().st_mtime, reverse=True):
        header: dict[str, Any] = {}
        n = 0
        try:
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec.get("role") == HEADER_ROLE:
                        header = {k: v for k, v in rec.items() if k != "role"}
                    else:
                        n += 1
        except Exception:
            continue
        out.append((p, header, n))
    return out
