"""Persistent task tracker for the agent.

Tasks live in ~/.bayou/tasks.json. The model can create/update/list them
via tool calls so it has a durable view of what it intends to do, what's
in progress, and what's blocked.

Schema per task:
  id          str (zero-padded integer)
  subject     short title
  description longer body
  status      pending | in_progress | completed | deleted
  active_form present-continuous form for spinner display
  created_at  ISO timestamp
  updated_at  ISO timestamp
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from bayou.config import BAYOU_DIR


TASKS_FILE = BAYOU_DIR / "tasks.json"


@dataclass
class Task:
    id: str
    subject: str
    description: str = ""
    status: str = "pending"  # pending | in_progress | completed | deleted
    active_form: str = ""
    created_at: float = field(default_factory=lambda: time.time())
    updated_at: float = field(default_factory=lambda: time.time())


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime())


class TaskStore:
    """In-memory list backed by a JSON file. Reads on first access, writes
    after every mutation. Concurrent access not handled — single-process."""

    def __init__(self, path: Path = TASKS_FILE):
        self.path = path
        self._tasks: list[Task] | None = None

    def _load(self) -> list[Task]:
        if self._tasks is not None:
            return self._tasks
        if not self.path.exists():
            self._tasks = []
            return self._tasks
        try:
            data = json.loads(self.path.read_text())
        except Exception:
            self._tasks = []
            return self._tasks
        out: list[Task] = []
        for d in data:
            try:
                out.append(Task(**d))
            except TypeError:
                continue
        self._tasks = out
        return self._tasks

    def _save(self) -> None:
        if self._tasks is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(t) for t in self._tasks]
        self.path.write_text(json.dumps(payload, indent=2))

    def _next_id(self) -> str:
        tasks = self._load()
        used = set()
        for t in tasks:
            try:
                used.add(int(t.id))
            except ValueError:
                continue
        n = 1
        while n in used:
            n += 1
        return str(n)

    def create(self, subject: str, description: str = "", active_form: str = "") -> Task:
        tid = self._next_id()
        t = Task(id=tid, subject=subject, description=description, active_form=active_form)
        self._load().append(t)
        self._save()
        return t

    def update(
        self,
        task_id: str,
        status: str | None = None,
        subject: str | None = None,
        description: str | None = None,
        active_form: str | None = None,
    ) -> Task | None:
        tasks = self._load()
        for t in tasks:
            if t.id == task_id:
                if status is not None:
                    t.status = status
                if subject is not None:
                    t.subject = subject
                if description is not None:
                    t.description = description
                if active_form is not None:
                    t.active_form = active_form
                t.updated_at = time.time()
                self._save()
                return t
        return None

    def list(self, include_deleted: bool = False) -> list[Task]:
        return [
            t for t in self._load()
            if include_deleted or t.status != "deleted"
        ]

    def get(self, task_id: str) -> Task | None:
        for t in self._load():
            if t.id == task_id:
                return t
        return None
