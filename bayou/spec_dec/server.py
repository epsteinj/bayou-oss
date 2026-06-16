"""Draft model HTTP server.

Runs an mlx_lm model and exposes a small JSON-RPC-over-HTTP protocol so
a remote process (bayou running on the same Mac, or eventually an iPhone
over USB-C) can use this process as the draft side of speculative
decoding.

The protocol is intentionally narrow so the iOS port (Swift + MLX-Swift)
can implement the same surface area.

Endpoints
---------
GET  /health
  → {"ok": true, "model": "<dir>", "vocab_size": N, "cache_offset": N}

POST /reset
  body: {}
  → {"ok": true, "cache_offset": 0}
  Drops the KV cache, fresh state.

POST /prefill
  body: {"tokens": [int, ...]}
  → {"ok": true, "cache_offset": N}
  Feeds tokens through the model so the cache reflects the prompt.
  Caller is expected to send the FULL prompt (including any prior
  history). Server is stateless beyond the cache; if the client
  changes prompts, it should /reset first.

POST /draft
  body: {"prev_token": int | null, "n": K}
  → {"tokens": [int, ...], "cache_offset": N}
  Autoregressively generate K tokens. `prev_token`, if given, is fed
  as the first input (the token the parent emitted last). If null,
  uses the cache's last position to draft from.

POST /rewind
  body: {"n": int}
  → {"ok": true, "cache_offset": N}
  Rewind the cache by n tokens. Called after partial accept: if the
  target accepted j of K drafted tokens, the client tells us to
  rewind by (K - j) so future drafts continue from the right state.

Usage:
  uv run python -m bayou.spec_dec.server \\
      --model ~/.cache/moss_draft_model \\
      --host 127.0.0.1 \\
      --port 8717
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache, trim_prompt_cache


class _State:
    """Holds the model + cache. Synchronization via _lock since HTTP
    requests can arrive from concurrent connections, but generation is
    not thread-safe in mlx_lm."""

    def __init__(self, model_dir: str):
        self.model_dir = Path(model_dir)
        print(f"[draft-server] loading {self.model_dir} ...", file=sys.stderr)
        self.model, self.tokenizer = load(str(self.model_dir))
        print(f"[draft-server] model loaded", file=sys.stderr)
        self.cache = make_prompt_cache(self.model)
        self.lock = threading.Lock()

    # ---------- cache state ----------

    @property
    def cache_offset(self) -> int:
        if not self.cache:
            return 0
        return getattr(self.cache[0], "offset", 0)

    def reset(self) -> int:
        self.cache = make_prompt_cache(self.model)
        return 0

    # ---------- prefill ----------

    def prefill(self, tokens: list[int]) -> int:
        if not tokens:
            return self.cache_offset
        # Chunk in case the caller sends a huge prompt; bounds activation
        # memory per chunk.
        CHUNK = 256
        x = mx.array(tokens, dtype=mx.uint32)
        i = 0
        while i < len(tokens):
            j = min(i + CHUNK, len(tokens))
            self.model(x[i:j][None], cache=self.cache)
            mx.eval([c.state for c in self.cache])
            i = j
            mx.clear_cache()
        return self.cache_offset

    # ---------- draft ----------

    def draft(self, prev_token: int | None, n: int) -> tuple[list[int], int]:
        out: list[int] = []
        cur = prev_token
        for _ in range(n):
            if cur is None:
                # No explicit prev token: skip one position via empty step.
                # In practice the caller should always pass prev_token.
                return out, self.cache_offset
            x = mx.array([[cur]], dtype=mx.uint32)
            logits = self.model(x, cache=self.cache)
            # logits shape: (1, 1, vocab)
            next_id = int(mx.argmax(logits[:, -1, :], axis=-1).item())
            mx.eval([c.state for c in self.cache])
            out.append(next_id)
            cur = next_id
        return out, self.cache_offset

    # ---------- rewind ----------

    def rewind(self, n: int) -> int:
        if n <= 0:
            return self.cache_offset
        trim_prompt_cache(self.cache, n)
        return self.cache_offset


# ---------- HTTP layer ----------


class _Handler(BaseHTTPRequestHandler):
    state: _State  # set as a class attribute by main()

    # Quiet the default logging to stderr.
    def log_message(self, fmt, *args):
        return

    # --- helpers ---

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict[str, Any]:
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        raw = self.rfile.read(n)
        return json.loads(raw.decode("utf-8"))

    # --- routes ---

    def do_GET(self):
        if self.path == "/health":
            tok = self.state.tokenizer
            self._send_json(200, {
                "ok": True,
                "model": str(self.state.model_dir),
                "vocab_size": getattr(tok, "vocab_size", -1),
                "cache_offset": self.state.cache_offset,
            })
            return
        self._send_json(404, {"ok": False, "error": "not found"})

    def do_POST(self):
        try:
            body = self._read_json()
        except json.JSONDecodeError as e:
            self._send_json(400, {"ok": False, "error": f"bad json: {e}"})
            return

        s = self.state
        if self.path == "/reset":
            with s.lock:
                offs = s.reset()
            self._send_json(200, {"ok": True, "cache_offset": offs})
            return

        if self.path == "/prefill":
            tokens = body.get("tokens") or []
            try:
                with s.lock:
                    offs = s.prefill([int(t) for t in tokens])
                self._send_json(200, {"ok": True, "cache_offset": offs})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            return

        if self.path == "/draft":
            prev = body.get("prev_token")
            n = int(body.get("n", 1))
            try:
                with s.lock:
                    toks, offs = s.draft(prev, n)
                self._send_json(200, {"tokens": toks, "cache_offset": offs})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            return

        if self.path == "/rewind":
            n = int(body.get("n", 0))
            try:
                with s.lock:
                    offs = s.rewind(n)
                self._send_json(200, {"ok": True, "cache_offset": offs})
            except Exception as e:
                self._send_json(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})
            return

        self._send_json(404, {"ok": False, "error": "not found"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Path to the mlx_lm model dir to serve as draft.")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8717)
    args = ap.parse_args()

    _Handler.state = _State(args.model)
    server = ThreadingHTTPServer((args.host, args.port), _Handler)
    print(
        f"[draft-server] listening on http://{args.host}:{args.port}  (model={args.model})",
        file=sys.stderr,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
