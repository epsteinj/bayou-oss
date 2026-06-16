"""Inference worker — runs MossBackend in its own process.

Why this exists
---------------
MLX/Metal allocations made by a process include a substantial chunk of
*wired* (kernel-pinned, non-pageable) memory. On macOS those wired
pages are bound to the owning process — but in practice the Metal
driver state and IOAccelerator surfaces can accumulate across repeated
MLX loads in the same Python process, and `mx.clear_cache()` doesn't
touch them. Across many `bayou` launches you end up with multi-GB of
wired memory that only a reboot fully frees.

The fix: load the model in a subprocess. When the subprocess exits,
*all* of its allocations (wired, anonymous, file-backed) are reclaimed
by the kernel. The bayou CLI process itself stays small.

Wire protocol
-------------
Newline-delimited JSON on stdin (requests) and stdout (responses).
stderr is inherited from the parent so the user still sees model-load
progress and warnings without any plumbing.

Request shapes:
    {"id": <int>, "method": "init",         "params": {...}}     # construct backend
    {"id": <int>, "method": "stream",       "params": {...}}     # generate (streaming)
    {"id": <int>, "method": "reset_cache"}
    {"id": <int>, "method": "try_load_persistent_cache",
                  "params": {"prompt": "..."}}
    {"id": <int>, "method": "save_persistent_cache"}
    {"id": <int>, "method": "close"}                              # cleanup + exit

Response shapes:
    {"id": <int>, "type": "ok"}                                   # method done, no value
    {"id": <int>, "type": "result", "value": <json>}              # method returned a value
    {"id": <int>, "type": "event",  "event": <StreamEvent dict>}  # streaming chunk
    {"id": <int>, "type": "end"}                                  # stream complete
    {"id": <int>, "type": "error",  "data": "<message + traceback>"}

Run with:  python -m bayou.inference_worker
"""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import traceback
from dataclasses import asdict
from typing import Any

from bayou.conversation.state import (
    Conversation,
    Message,
    ToolCall,
)
from bayou.model import MossBackend


def _conversation_from_json(d: dict[str, Any]) -> Conversation:
    """Reconstruct a Conversation from its JSON dict form (dataclasses.asdict)."""
    conv = Conversation(system=None)
    conv.messages = []
    for m in d.get("messages", []):
        tcs = [
            ToolCall(id=tc["id"], name=tc["name"], arguments=tc.get("arguments") or {})
            for tc in (m.get("tool_calls") or [])
        ]
        conv.messages.append(
            Message(
                role=m["role"],
                content=m.get("content", ""),
                tool_calls=tcs,
                tool_call_id=m.get("tool_call_id"),
                name=m.get("name"),
            )
        )
    return conv


def _emit(payload: dict[str, Any]) -> None:
    """Write a single JSON response line to stdout. Flushed eagerly so
    the parent sees streaming events as they're produced."""
    sys.stdout.write(json.dumps(payload, default=str) + "\n")
    sys.stdout.flush()


def _handle(backend_holder: dict, req: dict[str, Any]) -> None:
    """Dispatch one request. backend_holder is a 1-element dict so we
    can mutate it from inside (init / close)."""
    req_id = req.get("id")
    method = req.get("method")
    params: dict[str, Any] = req.get("params") or {}

    try:
        if method == "init":
            backend_holder["backend"] = MossBackend(**params)
            _emit({"id": req_id, "type": "ok"})
            return

        backend = backend_holder.get("backend")
        if backend is None:
            _emit({
                "id": req_id, "type": "error",
                "data": f"method '{method}' called before init",
            })
            return

        if method == "stream":
            conv = _conversation_from_json(params["conv"])
            tool_schemas = params.get("tool_schemas") or []
            max_tokens = params.get("max_tokens", 1024)
            enable_thinking = params.get("enable_thinking", True)
            for ev in backend.stream(
                conv=conv,
                tool_schemas=tool_schemas,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            ):
                _emit({"id": req_id, "type": "event", "event": asdict(ev)})
            _emit({"id": req_id, "type": "end"})

        elif method == "reset_cache":
            backend.reset_cache()
            _emit({"id": req_id, "type": "ok"})

        elif method == "try_load_persistent_cache":
            n = backend.try_load_persistent_cache(prompt=params["prompt"])
            _emit({"id": req_id, "type": "result", "value": int(n)})

        elif method == "save_persistent_cache":
            backend.save_persistent_cache()
            _emit({"id": req_id, "type": "ok"})

        elif method == "close":
            backend.close()
            backend_holder["backend"] = None
            _emit({"id": req_id, "type": "ok"})
            sys.exit(0)

        else:
            _emit({
                "id": req_id, "type": "error",
                "data": f"unknown method '{method}'",
            })

    except SystemExit:
        raise
    except BaseException as e:
        _emit({
            "id": req_id, "type": "error",
            "data": f"{type(e).__name__}: {e}\n{traceback.format_exc()}",
        })


def _start_parent_watchdog(poll_seconds: float = 1.0) -> None:
    """Exit the moment our parent (the bayou CLI) dies.

    The stdin-EOF check in main() only fires *between* requests — while we
    are blocked inside backend.stream() generating tokens, we don't read
    stdin and won't notice a dead parent until generation finishes. If the
    parent died by SIGABRT (Metal OOM) / SIGKILL, atexit never ran our
    close(), so without this we'd linger as an orphan holding the whole
    model resident.

    A daemon thread polls getppid(); when we're reparented (parent gone →
    ppid becomes 1 on macOS/Linux), we os._exit(0). No clean close() is
    needed for memory: the kernel reclaims *all* of a process's allocations
    (wired Metal pages, mmap'd weights, anonymous) on exit — that's the
    whole premise of running the model in a subprocess.
    """
    start_ppid = os.getppid()

    def _watch() -> None:
        while True:
            time.sleep(poll_seconds)
            ppid = os.getppid()
            if ppid != start_ppid or ppid == 1:
                os._exit(0)

    threading.Thread(target=_watch, name="parent-watchdog", daemon=True).start()


def main() -> int:
    """Read requests from stdin, dispatch, write responses to stdout.
    Exits when stdin closes (parent gone) or after a close request."""
    _start_parent_watchdog()
    backend_holder: dict = {"backend": None}
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            _emit({"id": None, "type": "error", "data": f"bad JSON: {e}"})
            continue
        _handle(backend_holder, req)

    # stdin closed → parent died. Try to clean up so Metal pages get freed
    # before our own exit.
    b = backend_holder.get("backend")
    if b is not None:
        try:
            b.close()
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
