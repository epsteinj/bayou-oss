"""Timed reminders / scheduled prompts.

A scheduled item:
  {
    "id": "...",
    "fire_at": <unix timestamp>,
    "message": <text to inject as a user prompt when due>,
    "description": <short label>
  }

A background thread polls every ~5s. When something is due, it's moved to
a "pending" queue. At the next user prompt cycle, the App drains the queue
and either:
  - if user typed something: prepend the scheduled prompt(s) as system notes
  - if user typed nothing (idle): fire the highest-priority scheduled item
    as an auto-prompt

For M7, we keep this minimal: only the "system note at next prompt" path.
Autonomous firing is M8+ territory.

Persistence at ~/.bayou/schedule.json.
"""

from __future__ import annotations

import json
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

from bayou.config import BAYOU_DIR


SCHEDULE_FILE = BAYOU_DIR / "schedule.json"
POLL_INTERVAL_S = 5


@dataclass
class ScheduledItem:
    id: str
    fire_at: float
    message: str
    description: str = ""

    @property
    def due(self) -> bool:
        return time.time() >= self.fire_at


class Scheduler:
    """In-memory list backed by a JSON file, plus a poller thread."""

    def __init__(self, path: Path = SCHEDULE_FILE):
        self.path = path
        self._items: list[ScheduledItem] = self._load()
        self._lock = threading.Lock()
        self._fired: list[ScheduledItem] = []
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------- persistence ----------

    def _load(self) -> list[ScheduledItem]:
        if not self.path.exists():
            return []
        try:
            data = json.loads(self.path.read_text())
        except Exception:
            return []
        out: list[ScheduledItem] = []
        for d in data:
            try:
                out.append(ScheduledItem(**d))
            except TypeError:
                continue
        return out

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps([asdict(i) for i in self._items], indent=2))

    # ---------- CRUD ----------

    def add(self, fire_at: float, message: str, description: str = "") -> ScheduledItem:
        with self._lock:
            item = ScheduledItem(
                id=uuid.uuid4().hex[:8],
                fire_at=fire_at,
                message=message,
                description=description,
            )
            self._items.append(item)
            self._save()
        return item

    def remove(self, item_id: str) -> bool:
        with self._lock:
            for i, it in enumerate(self._items):
                if it.id == item_id:
                    self._items.pop(i)
                    self._save()
                    return True
        return False

    def list_pending(self) -> list[ScheduledItem]:
        with self._lock:
            return list(self._items)

    # ---------- firing ----------

    def drain_fired(self) -> list[ScheduledItem]:
        """Return + clear any items that have come due since the last drain."""
        with self._lock:
            ready = [it for it in self._items if it.due]
            self._fired.extend(ready)
            self._items = [it for it in self._items if not it.due]
            if ready:
                self._save()
            out = self._fired[:]
            self._fired.clear()
        return out

    # ---------- thread ----------

    def start(self) -> None:
        if self._thread is not None:
            return

        def _runner():
            while not self._stop_evt.wait(POLL_INTERVAL_S):
                with self._lock:
                    due = [it for it in self._items if it.due]
                    if due:
                        self._fired.extend(due)
                        self._items = [it for it in self._items if not it.due]
                        self._save()

        self._thread = threading.Thread(target=_runner, daemon=True, name="bayou-scheduler")
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._thread = None
