"""Streaming parser for Qwen3 tool-call output.

Qwen3 emits tool calls inline within text as:
    <tool_call>
    {"name": "bash", "arguments": {"command": "ls"}}
    </tool_call>

We consume the token stream char-by-char, buffer until we either:
  - emit free text chunks (when outside a tool_call block)
  - emit a parsed tool call (when </tool_call> closes one)

This is implemented as a small state machine so the harness can render
plain text live and only treat the tool-call body as JSON once closed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Iterator


OPEN_TAG = "<tool_call>"
CLOSE_TAG = "</tool_call>"

# Qwen3.5 and other reasoning models emit <think>...</think> blocks of
# extended reasoning before the actual response/tool call. We surface
# these as a separate event kind so the renderer can show them as a
# compact "thinking…" status instead of cluttering the response panel.
THINK_OPEN_TAG = "<think>"
THINK_CLOSE_TAG = "</think>"

# Some Qwen and Hermes-derived models emit tool calls in XML-ish form:
#
#     <function=name>
#     <parameter=key>value</parameter>
#     <parameter=other>...</parameter>
#     </function>
#
# We accept either this form or the canonical JSON form inside <tool_call>.
_FUNCTION_TAG_RE = re.compile(r"<function=([\w.\-_]+)>(.*?)</function>", re.DOTALL)
_PARAMETER_TAG_RE = re.compile(r"<parameter=([\w.\-_]+)>(.*?)</parameter>", re.DOTALL)


def _parse_function_xml(body: str) -> dict | None:
    """Try parsing the body as the `<function=…>` XML format. Return a
    canonical {name, arguments} dict, or None if the body doesn't match."""
    m = _FUNCTION_TAG_RE.search(body)
    if not m:
        return None
    name = m.group(1)
    inner = m.group(2)
    args: dict[str, Any] = {}
    for pm in _PARAMETER_TAG_RE.finditer(inner):
        key = pm.group(1)
        val_str = pm.group(2).strip()
        # Best-effort: JSON-decode the value (handles bools, numbers, lists).
        try:
            args[key] = json.loads(val_str)
        except json.JSONDecodeError:
            args[key] = val_str
    return {"name": name, "arguments": args}


@dataclass
class ParseEvent:
    kind: str  # "text" or "tool_call" or "error"
    text: str = ""
    tool_call: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class StreamParser:
    """Feed chunks via `feed(chunk)`, drain events via the returned iterator.

    Multiple tool calls per generation are supported; they appear in order.
    Tool-call JSON is parsed once the closing tag is seen.
    """

    buf: str = ""
    in_call: bool = False
    call_body: str = ""
    in_think: bool = False
    pending: list[ParseEvent] = field(default_factory=list)

    def feed(self, chunk: str) -> list[ParseEvent]:
        """Push a new chunk; return any newly-completed events."""
        out: list[ParseEvent] = []
        self.buf += chunk

        while self.buf:
            if self.in_think:
                # Inside <think>…</think> — emit thinking chunks until we
                # see </think>. We must NOT emit characters that could be
                # the start of a "</think>" tail; otherwise the closing
                # tag is split across chunks and never found.
                idx = self.buf.find(THINK_CLOSE_TAG)
                if idx == -1:
                    safe = _safe_emit_len(self.buf, THINK_CLOSE_TAG)
                    if safe > 0:
                        out.append(ParseEvent(kind="thinking", text=self.buf[:safe]))
                        self.buf = self.buf[safe:]
                    break
                # Closing think tag found.
                if idx > 0:
                    out.append(ParseEvent(kind="thinking", text=self.buf[:idx]))
                self.buf = self.buf[idx + len(THINK_CLOSE_TAG):]
                self.in_think = False
                out.append(ParseEvent(kind="thinking_end"))
                continue

            if not self.in_call:
                # Look for OPEN_TAG. Emit any text before it. We have to be
                # careful about partial matches: if the buffer ends in
                # something that could be the start of OPEN_TAG, keep it
                # buffered.
                tool_idx = self.buf.find(OPEN_TAG)
                think_idx = self.buf.find(THINK_OPEN_TAG)
                # Decide which (if either) tag fires first.
                candidates = [
                    (i, tag, kind) for i, tag, kind in (
                        (tool_idx, OPEN_TAG, "tool"),
                        (think_idx, THINK_OPEN_TAG, "think"),
                    ) if i != -1
                ]
                if not candidates:
                    # No tags. Emit text minus any partial-match tail.
                    safe = min(
                        _safe_emit_len(self.buf, OPEN_TAG),
                        _safe_emit_len(self.buf, THINK_OPEN_TAG),
                    )
                    if safe > 0:
                        out.append(ParseEvent(kind="text", text=self.buf[:safe]))
                        self.buf = self.buf[safe:]
                    break
                idx, tag, kind = min(candidates, key=lambda x: x[0])
                if idx > 0:
                    out.append(ParseEvent(kind="text", text=self.buf[:idx]))
                self.buf = self.buf[idx + len(tag):]
                if kind == "tool":
                    self.in_call = True
                    self.call_body = ""
                else:
                    self.in_think = True
                    out.append(ParseEvent(kind="thinking_start"))
                continue
            # In a tool_call. Look for CLOSE_TAG.
            idx = self.buf.find(CLOSE_TAG)
            if idx == -1:
                # No close yet. Accumulate, but again be careful about
                # partial match of CLOSE_TAG at the tail.
                safe = _safe_emit_len(self.buf, CLOSE_TAG)
                if safe > 0:
                    self.call_body += self.buf[:safe]
                    self.buf = self.buf[safe:]
                break
            # Close found.
            self.call_body += self.buf[:idx]
            self.buf = self.buf[idx + len(CLOSE_TAG):]
            body = self.call_body.strip()
            self.call_body = ""
            self.in_call = False
            # Try the JSON form first (Qwen3-30B-A3B / canonical). If that
            # fails, fall back to the XML-ish <function=...> form (Qwen3.5
            # and Hermes-family).
            obj: dict | None = None
            try:
                obj = json.loads(body)
            except json.JSONDecodeError:
                obj = _parse_function_xml(body)
                if obj is None:
                    out.append(
                        ParseEvent(
                            kind="error",
                            error=f"could not parse tool_call (neither JSON nor <function=…>): {body!r}",
                        )
                    )
                    continue
            # Normalize to {name, arguments}.
            name = obj.get("name") or (obj.get("function") or {}).get("name")
            args = obj.get("arguments") or (obj.get("function") or {}).get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    pass
            if not name:
                out.append(ParseEvent(kind="error", error=f"tool_call missing name: {body}"))
                continue
            out.append(ParseEvent(kind="tool_call", tool_call={"name": name, "arguments": args}))

        return out

    def flush(self) -> list[ParseEvent]:
        """Emit any buffered text (used at end of stream)."""
        out: list[ParseEvent] = []
        if self.in_call and self.call_body:
            out.append(
                ParseEvent(
                    kind="error",
                    error=f"unterminated <tool_call> at end of stream: {self.call_body!r}",
                )
            )
        elif self.buf:
            out.append(ParseEvent(kind="text", text=self.buf))
            self.buf = ""
        return out


def _safe_emit_len(buf: str, tag: str) -> int:
    """Return the number of leading chars in `buf` that are safe to emit
    without breaking a possible partial match of `tag` at the end."""
    # If the buffer's tail could be a prefix of tag, hold those back.
    n = min(len(buf), len(tag) - 1)
    for i in range(n, 0, -1):
        if tag.startswith(buf[-i:]):
            return len(buf) - i
    return len(buf)


def iter_events(parser: StreamParser, chunks: Iterator[str]) -> Iterator[ParseEvent]:
    """Convenience: drive a parser from a chunk iterator."""
    for chunk in chunks:
        for ev in parser.feed(chunk):
            yield ev
    for ev in parser.flush():
        yield ev
