"""SubprocessBackend — drop-in MossBackend replacement that runs the
model in a child process.

Why: when bayou exits cleanly the in-process MossBackend calls
`mx.clear_cache()` + `evict_model_pages()` and drops references — but
the Metal driver retains substantial wired/IOAccelerator state that's
only fully released when the OWNING PROCESS DIES. Across many bayou
launches, that state accumulates into multi-GB of wired memory that
only a reboot reclaims.

Subprocess isolation fixes this: every chat session spawns a fresh
worker. When the user exits, we SIGTERM the worker; the kernel
reclaims *everything* it allocated, including wired Metal pages.

The wrapper mimics MossBackend's public interface so the app /
slash-commands don't need to know they're talking to a subprocess.
"""

from __future__ import annotations

import json
import os
import signal as _signal
import subprocess
import sys
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Iterator, Optional

from bayou.conversation import Conversation
from bayou.model.backend import StreamEvent


class SubprocessBackend:
    """Spawns `python -m bayou.inference_worker` and proxies calls to it
    over JSON-line stdin/stdout. The worker's stderr is inherited so the
    user still sees model-load progress and warnings."""

    def __init__(self, **backend_kwargs: Any) -> None:
        self._next_id = 1
        self._proc: Optional[subprocess.Popen] = None
        self._spawn()

        # The init request mirrors MossBackend's __init__ kwargs verbatim.
        # We jsonify Path objects via str() since Path isn't JSON-native.
        params = {
            k: (str(v) if hasattr(v, "__fspath__") else v)
            for k, v in backend_kwargs.items()
            if v is not None
        }
        self._call("init", params, await_ok=True)

        # Expose a couple of attributes the app reads directly on the
        # backend. We pull them from the worker init params; the worker
        # doesn't currently echo them back (it could, but these are all
        # caller-provided so we already know them).
        self.model_dir = backend_kwargs.get("model_dir")
        self.draft_model_dir = backend_kwargs.get("draft_model_dir")
        self.draft_url = backend_kwargs.get("draft_url")
        # Mirrored so /model's status line reports the worker's config
        # correctly (it reads these off the backend object directly).
        self.offload = backend_kwargs.get("offload", False)
        self.cap = backend_kwargs.get("cap")

    # ---------- worker process lifecycle ----------

    def _spawn(self) -> None:
        # Run with the same Python interpreter that imported us; -u so
        # stdout isn't line-buffered. Inherit stderr so model-load
        # progress, MLX warnings etc. surface naturally for the user.
        self._proc = subprocess.Popen(
            [sys.executable, "-u", "-m", "bayou.inference_worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,  # inherit
            bufsize=1,    # line-buffered on text mode
            text=True,
        )

    def _send(self, payload: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, default=_default) + "\n")
        self._proc.stdin.flush()

    def _recv(self) -> Optional[dict[str, Any]]:
        """Read one JSON line from the worker. Returns None on EOF."""
        assert self._proc is not None and self._proc.stdout is not None
        line = self._proc.stdout.readline()
        if not line:
            return None
        return json.loads(line)

    def _call(self, method: str, params: Optional[dict] = None, *, await_ok: bool = False) -> Any:
        """Send a non-streaming request, drain responses until we see the
        matching `ok`/`result`/`error`. Returns the result value (or None
        for ok)."""
        my_id = self._next_id
        self._next_id += 1
        self._send({"id": my_id, "method": method, "params": params or {}})

        while True:
            msg = self._recv()
            if msg is None:
                raise RuntimeError(
                    f"inference worker died before responding to '{method}'"
                )
            if msg.get("id") != my_id:
                # Stray event from an earlier request; ignore.
                continue
            t = msg.get("type")
            if t == "error":
                raise RuntimeError(f"worker error in '{method}': {msg.get('data')}")
            if t == "ok":
                return None
            if t == "result":
                return msg.get("value")
            # Unexpected for non-streaming methods.
            raise RuntimeError(f"unexpected '{t}' from worker for '{method}'")

    # ---------- MossBackend-shaped public API ----------

    def stream(
        self,
        conv: Conversation,
        tool_schemas: list[dict[str, Any]],
        max_tokens: int = 1024,
        enable_thinking: bool = True,
    ) -> Iterator[StreamEvent]:
        """Yield StreamEvents from the worker as they arrive."""
        my_id = self._next_id
        self._next_id += 1
        self._send({
            "id": my_id,
            "method": "stream",
            "params": {
                "conv": _conversation_to_json(conv),
                "tool_schemas": tool_schemas,
                "max_tokens": max_tokens,
                "enable_thinking": enable_thinking,
            },
        })

        while True:
            msg = self._recv()
            if msg is None:
                raise RuntimeError("inference worker died mid-stream")
            if msg.get("id") != my_id:
                continue
            t = msg.get("type")
            if t == "event":
                ev = msg["event"]
                yield StreamEvent(
                    kind=ev["kind"],
                    text=ev.get("text", ""),
                    tool_call=ev.get("tool_call"),
                    stop_reason=ev.get("stop_reason"),
                )
            elif t == "end":
                return
            elif t == "error":
                raise RuntimeError(f"worker stream error: {msg.get('data')}")
            else:
                raise RuntimeError(f"unexpected stream message type: {t}")

    def reset_cache(self) -> None:
        self._call("reset_cache", await_ok=True)

    def try_load_persistent_cache(self, prompt: str) -> int:
        val = self._call("try_load_persistent_cache", {"prompt": prompt})
        return int(val or 0)

    def save_persistent_cache(self) -> None:
        self._call("save_persistent_cache", await_ok=True)

    def close(self) -> None:
        """Tell the worker to clean up, then ensure the process is gone.
        SIGTERM with 3s grace, SIGKILL otherwise. The forceful path is
        belt-and-suspenders — close() should be the common case."""
        if self._proc is None:
            return
        try:
            # Best-effort graceful close. Worker calls MossBackend.close()
            # then sys.exit(0).
            self._send({"id": self._next_id, "method": "close"})
            self._next_id += 1
        except (BrokenPipeError, OSError):
            pass
        try:
            self._proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            try:
                self._proc.send_signal(_signal.SIGTERM)
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
                self._proc.wait()
        finally:
            self._proc = None


# ---------- helpers ----------


def _default(o: Any) -> Any:
    """JSON fallback for things like Path."""
    if hasattr(o, "__fspath__"):
        return str(o)
    if is_dataclass(o):
        return asdict(o)
    raise TypeError(f"not JSON-serializable: {type(o).__name__}")


def _conversation_to_json(conv: Conversation) -> dict[str, Any]:
    """Serialize a Conversation to a dict the worker can rebuild."""
    return {
        "messages": [
            {
                "role": m.role,
                "content": m.content,
                "tool_calls": [
                    {"id": tc.id, "name": tc.name, "arguments": tc.arguments}
                    for tc in (m.tool_calls or [])
                ],
                "tool_call_id": m.tool_call_id,
                "name": m.name,
            }
            for m in conv.messages
        ]
    }
