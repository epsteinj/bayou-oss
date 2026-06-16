"""Single-instance lock file.

Two concurrent bayou processes each peak around 17 GB MLX during model
load (before offload drops the routed experts), which together exceeds
macOS's ~18 GB Metal-wired-memory budget on a 24 GB Mac and causes
"Insufficient Memory" crashes. So we enforce one-at-a-time by default.

Lock format (~/.bayou/bayou.pid):
    <pid>\n<start_epoch_seconds>\n<argv_summary>\n

Behavior:
    - acquire(): if a live process already holds it, raise InstanceConflict.
    - release(): remove the file. Safe to call multiple times.
    - Stale-pid detection: if the recorded pid isn't running, we ignore the
      existing file and take it over.
"""

from __future__ import annotations

import atexit
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from bayou.config import BAYOU_DIR


LOCK_FILE = BAYOU_DIR / "bayou.pid"


@dataclass
class InstanceConflict(Exception):
    pid: int
    started_at: float
    argv: str

    def __str__(self) -> str:
        age = time.time() - self.started_at
        when = time.strftime("%H:%M:%S", time.localtime(self.started_at))
        return (
            f"another bayou is already running (pid {self.pid}, started {when}, "
            f"running {int(age)}s). kill it first or pass --allow-concurrent."
        )


def _pid_alive(pid: int) -> bool:
    """Return True if the given pid is a live process owned by this user."""
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, PermissionError):
        return False
    except OSError:
        return False


def acquire(allow_concurrent: bool = False) -> None:
    """Acquire the single-instance lock. Raises InstanceConflict if another
    bayou is alive. Registers an atexit handler to release on shutdown."""
    BAYOU_DIR.mkdir(parents=True, exist_ok=True)
    if LOCK_FILE.exists():
        try:
            text = LOCK_FILE.read_text().strip().splitlines()
            pid = int(text[0])
            started_at = float(text[1]) if len(text) > 1 else 0.0
            argv = text[2] if len(text) > 2 else ""
        except (ValueError, IndexError):
            pid, started_at, argv = -1, 0.0, ""
        if _pid_alive(pid) and pid != os.getpid():
            if allow_concurrent:
                # User opted in. Don't take the lock; let the other one keep it.
                return
            raise InstanceConflict(pid=pid, started_at=started_at, argv=argv)

    # Write our own lock.
    argv_summary = " ".join(sys.argv)
    if len(argv_summary) > 200:
        argv_summary = argv_summary[:197] + "…"
    LOCK_FILE.write_text(f"{os.getpid()}\n{time.time()}\n{argv_summary}\n")
    atexit.register(release)


def release() -> None:
    """Remove the lock file IF it points to this process."""
    try:
        if not LOCK_FILE.exists():
            return
        text = LOCK_FILE.read_text().strip().splitlines()
        pid = int(text[0]) if text else -1
        if pid == os.getpid():
            LOCK_FILE.unlink()
    except (OSError, ValueError):
        pass
