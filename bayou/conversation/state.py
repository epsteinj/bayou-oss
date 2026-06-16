"""Conversation primitives: messages, tool calls, tool results.

Keep this dumb: just data classes + a list of messages. Backend-specific
formatting lives in model/. Persistence lives in conversation/persistence.py
(M2).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass
class ToolCall:
    """A single function-call request from the assistant."""
    id: str
    name: str
    arguments: dict[str, Any]

    @classmethod
    def new(cls, name: str, arguments: dict[str, Any]) -> "ToolCall":
        return cls(id=f"call_{uuid.uuid4().hex[:8]}", name=name, arguments=arguments)


@dataclass
class ToolResult:
    """The result we feed back to the model after executing a ToolCall."""
    tool_call_id: str
    name: str
    content: str
    is_error: bool = False


Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class Message:
    role: Role
    content: str = ""
    # Assistant messages may carry one or more tool_calls.
    tool_calls: list[ToolCall] = field(default_factory=list)
    # Tool messages carry the call_id they answer.
    tool_call_id: str | None = None
    name: str | None = None  # tool name (for tool messages)


class Conversation:
    """An ordered list of messages plus a system prompt."""

    def __init__(self, system: str | None = None):
        self.messages: list[Message] = []
        if system:
            self.messages.append(Message(role="system", content=system))

    def add_user(self, content: str) -> None:
        self.messages.append(Message(role="user", content=content))

    def add_assistant(self, content: str, tool_calls: list[ToolCall] | None = None) -> None:
        self.messages.append(
            Message(role="assistant", content=content, tool_calls=tool_calls or [])
        )

    def add_tool_result(self, result: ToolResult) -> None:
        self.messages.append(
            Message(
                role="tool",
                content=result.content,
                tool_call_id=result.tool_call_id,
                name=result.name,
            )
        )

    def __len__(self) -> int:
        return len(self.messages)
