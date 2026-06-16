"""Filesystem layout for bayou's state and config."""

from __future__ import annotations

import os
from pathlib import Path


BAYOU_DIR = Path(os.environ.get("BAYOU_HOME", str(Path.home() / ".bayou")))
SESSIONS_DIR = BAYOU_DIR / "sessions"
CONFIG_FILE = BAYOU_DIR / "config.toml"


def ensure_dirs() -> None:
    BAYOU_DIR.mkdir(parents=True, exist_ok=True)
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
