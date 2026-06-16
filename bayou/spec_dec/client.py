"""Remote draft model client.

Talks to a bayou.spec_dec.server (Python today, Swift+MLX on iPhone
later) over HTTP. Keeps the wire protocol minimal and chatty-friendly:
each spec-dec step makes 2 HTTP calls (/draft + /rewind), which on
localhost is ~5ms RTT round trip — small compared to target model
forward pass.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx


@dataclass
class HealthInfo:
    ok: bool
    model: str
    vocab_size: int
    cache_offset: int


class RemoteDraftClient:
    """HTTP client for a remote draft model.

    Usage:
        c = RemoteDraftClient("http://127.0.0.1:8717")
        c.reset()
        c.prefill([...tokens...])
        drafted = c.draft(prev_token=last, n=4)
        # ... target verifies, accepts j ...
        c.rewind(n=K - j)
    """

    def __init__(self, base_url: str, timeout_s: float = 60.0):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        # Persistent client keeps the TCP connection open across calls,
        # which matters since each spec-dec step makes 2 calls.
        self._http = httpx.Client(timeout=timeout_s, base_url=self.base_url)

    # ---------- queries ----------

    def health(self) -> HealthInfo:
        r = self._http.get("/health")
        r.raise_for_status()
        d = r.json()
        return HealthInfo(
            ok=bool(d.get("ok")),
            model=d.get("model", ""),
            vocab_size=int(d.get("vocab_size", -1)),
            cache_offset=int(d.get("cache_offset", 0)),
        )

    # ---------- mutations ----------

    def reset(self) -> int:
        r = self._http.post("/reset", json={})
        r.raise_for_status()
        return int(r.json().get("cache_offset", 0))

    def prefill(self, tokens: list[int]) -> int:
        r = self._http.post("/prefill", json={"tokens": list(tokens)})
        r.raise_for_status()
        return int(r.json().get("cache_offset", 0))

    def draft(self, prev_token: int | None, n: int) -> tuple[list[int], int]:
        r = self._http.post(
            "/draft",
            json={"prev_token": prev_token, "n": int(n)},
        )
        r.raise_for_status()
        d = r.json()
        return [int(t) for t in d.get("tokens", [])], int(d.get("cache_offset", 0))

    def rewind(self, n: int) -> int:
        if n <= 0:
            # No-op; saves a round trip.
            return -1
        r = self._http.post("/rewind", json={"n": int(n)})
        r.raise_for_status()
        return int(r.json().get("cache_offset", 0))

    def close(self) -> None:
        self._http.close()
