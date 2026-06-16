"""A deterministic Backend that replays canned responses.

Each `stream()` call pops the next scripted response and emits it as
StreamEvents — so a task can specify exactly what the "model" does on turn 1,
turn 2, … and we test how the HARNESS reacts (validation, recovery, blocking),
independent of any real model.

A scripted response is a list of (kind, payload) steps:
  ("text", "some words")                         → text event
  ("tool", {"name": "read", "arguments": {...}}) → tool_call event
  ("think", "reasoning")                         → thinking event

`raw` lets a task emit a literal token string the real StreamParser will see
(e.g. a malformed `<tool_call>` body), exercising the parser path too.
"""

from __future__ import annotations

from typing import Any, Iterator

from bayou.model.backend import StreamEvent


class ScriptedBackend:
    model_dir = "<scripted>"

    def __init__(self, responses: list[list[tuple[str, Any]]]):
        self._responses = list(responses)
        self._i = 0
        # Set by the harness to App-abort the current turn; invoked on an
        # ("abort", None) step to simulate a mid-stream Ctrl-C.
        self.abort_setter = None

    def stream(self, conv, tool_schemas, max_tokens: int = 1024, **_) -> Iterator[StreamEvent]:
        if self._i >= len(self._responses):
            # Nothing scripted for this loop iteration → produce a bare
            # text turn so the harness ends cleanly instead of hanging.
            yield StreamEvent(kind="text", text="(no more scripted output)")
            yield StreamEvent(kind="end")
            return
        steps = self._responses[self._i]
        self._i += 1
        for kind, payload in steps:
            if kind == "text":
                yield StreamEvent(kind="text", text=payload)
            elif kind == "tool":
                yield StreamEvent(kind="tool_call", tool_call=payload)
            elif kind == "think":
                yield StreamEvent(kind="thinking", text=payload)
            elif kind == "tool_error":
                # Simulate a <tool_call> the parser couldn't decode.
                yield StreamEvent(kind="tool_error", text=payload)
            elif kind == "oom":
                # Simulate a mid-stream Metal OOM the app should recover from.
                from bayou.runtime_safety import OOMError
                raise OOMError("simulated Metal Insufficient Memory")
            elif kind == "abort":
                # Simulate the user pressing Ctrl-C mid-stream: set the App's
                # abort flag, then yield one more event so the loop's top-of-
                # iteration abort check fires and breaks.
                if self.abort_setter is not None:
                    self.abort_setter()
                yield StreamEvent(kind="text", text="")
            elif kind == "raw":
                # Feed a literal string through the harness as text — used to
                # simulate output the parser must handle (malformed tags etc).
                yield StreamEvent(kind="text", text=payload)
        yield StreamEvent(kind="end")

    # No-ops so the App's cache/lifecycle calls don't blow up.
    def reset_cache(self) -> None: ...
    def close(self) -> None: ...
