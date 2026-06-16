"""One-command fake-iPhone bench.

Spawns `bayou.spec_dec.server` (the Python draft server that the iOS app
will eventually replace) in a subprocess, waits for /health, runs the
remote-spec-dec bench, tears the server down. Use this to get a localhost
baseline number before the iPhone comes online: when the iPhone arrives,
swap `--draft-url` for the iPhone's address and the numbers are directly
comparable.

Constraints:
  - Target model loads ~17 GB (Qwen3.6-35B) or ~12 GB (Qwen3-30B) into Metal.
  - Draft model loads ~1.5 GB on top.
  - Do NOT run while a bayou chat is active in another tab — the combined
    footprint will OOM the M-series GPU. `pkill -f bayou` first if needed.

Usage:
  uv run python scripts/fake_iphone_bench.py
  uv run python scripts/fake_iphone_bench.py --target ~/.cache/moss_qwen35b_model
  uv run python scripts/fake_iphone_bench.py --draft ~/.cache/moss_draft_model --port 8717
"""

from __future__ import annotations

import argparse
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx


REPO = Path(__file__).resolve().parent.parent


def _port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


def _wait_for_health(url: str, timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    with httpx.Client(timeout=2.0) as client:
        while time.monotonic() < deadline:
            try:
                r = client.get(f"{url}/health")
                if r.status_code == 200 and r.json().get("ok"):
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(0.5)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--target",
        default=str(Path.home() / ".cache/moss_qwen35b_model"),
        help="Target model dir (loads in this process via mlx_lm.load).",
    )
    ap.add_argument(
        "--draft",
        default=str(Path.home() / ".cache/moss_draft_model"),
        help="Draft model dir (loaded by the subprocess draft server).",
    )
    ap.add_argument("--port", type=int, default=8717)
    ap.add_argument("--max-tokens", type=int, default=80)
    ap.add_argument("--num-draft-tokens", type=int, default=4)
    ap.add_argument(
        "--keep-server",
        action="store_true",
        help="Leave the draft server running after the bench finishes "
        "(handy for poking with curl or running the bench again).",
    )
    args = ap.parse_args()

    if not _port_free(args.port):
        print(
            f"[fake-iphone] port {args.port} already in use. "
            "Another draft server (or bayou) is probably running.",
            file=sys.stderr,
        )
        return 1

    server_env = os.environ.copy()
    cmd = [
        sys.executable,
        "-m",
        "bayou.spec_dec.server",
        "--model",
        args.draft,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
    ]
    print(f"[fake-iphone] spawning draft server: {' '.join(cmd)}")
    server = subprocess.Popen(
        cmd,
        cwd=str(REPO),
        env=server_env,
        # Inherit stderr so user sees [draft-server] load messages live.
    )

    try:
        url = f"http://127.0.0.1:{args.port}"
        print(f"[fake-iphone] waiting for {url}/health ...")
        if not _wait_for_health(url, timeout=120.0):
            print("[fake-iphone] draft server did not come up in 120s", file=sys.stderr)
            return 2
        print("[fake-iphone] draft server ready")

        bench_cmd = [
            sys.executable,
            str(REPO / "scripts" / "bench_remote_spec_dec.py"),
            "--target",
            args.target,
            "--draft-url",
            url,
            "--max-tokens",
            str(args.max_tokens),
            "--num-draft-tokens",
            str(args.num_draft_tokens),
        ]
        print(f"[fake-iphone] running bench: {' '.join(bench_cmd)}")
        rc = subprocess.call(bench_cmd, cwd=str(REPO))
        if rc != 0:
            print(f"[fake-iphone] bench exited with code {rc}", file=sys.stderr)
            return rc
    finally:
        if args.keep_server:
            print(
                f"[fake-iphone] leaving draft server pid={server.pid} running. "
                f"Kill with: kill {server.pid}"
            )
        else:
            print("[fake-iphone] shutting down draft server")
            server.send_signal(signal.SIGINT)
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
