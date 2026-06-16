"""Backend abstraction.

A Backend takes a conversation + a tool schema list and yields a stream of
StreamEvents — either text chunks or completed tool calls. The harness
consumes these and renders / executes accordingly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator, Literal, Protocol

from bayou.conversation import Conversation


@dataclass
class StreamEvent:
    kind: Literal[
        "text",
        "tool_call",
        "tool_error",      # a <tool_call> block that couldn't be parsed
        "thinking",        # streaming chunk of reasoning text
        "thinking_start",
        "thinking_end",
        "end",
    ]
    text: str = ""
    tool_call: dict[str, Any] | None = None  # {id, name, arguments}
    stop_reason: str | None = None


class Backend(Protocol):
    def stream(
        self,
        conv: Conversation,
        tool_schemas: list[dict[str, Any]],
        max_tokens: int = 1024,
    ) -> Iterator[StreamEvent]:
        ...
