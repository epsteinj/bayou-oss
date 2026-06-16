"""task_create / task_update / task_list tools.

Exposes the persistent TaskStore to the model so it can track multi-step
work durably across turns and sessions.
"""

from __future__ import annotations

from typing import Any

from bayou.tasks import TaskStore
from bayou.tools.registry import Tool


_STORE = TaskStore()


def _create(args: dict[str, Any]) -> str:
    subject = args["subject"]
    description = args.get("description", "")
    active_form = args.get("active_form", "")
    t = _STORE.create(subject=subject, description=description, active_form=active_form)
    return f"created task #{t.id}: {t.subject}"


def _update(args: dict[str, Any]) -> str:
    task_id = str(args["task_id"])
    fields: dict[str, Any] = {}
    if "status" in args:
        s = args["status"]
        if s not in ("pending", "in_progress", "completed", "deleted"):
            return f"ERROR: invalid status {s!r} (must be pending/in_progress/completed/deleted)"
        fields["status"] = s
    if "subject" in args:
        fields["subject"] = args["subject"]
    if "description" in args:
        fields["description"] = args["description"]
    if "active_form" in args:
        fields["active_form"] = args["active_form"]
    t = _STORE.update(task_id, **fields)
    if t is None:
        return f"ERROR: no task with id={task_id}"
    return f"updated task #{t.id}: status={t.status}"


def _list(args: dict[str, Any]) -> str:
    include_deleted = bool(args.get("include_deleted", False))
    tasks = _STORE.list(include_deleted=include_deleted)
    if not tasks:
        return "(no tasks)"
    rows = []
    for t in tasks:
        rows.append(f"#{t.id:>3}  [{t.status:<11}]  {t.subject}")
    return "\n".join(rows)


TASK_CREATE = Tool(
    name="task_create",
    description=(
        "Add a task to the persistent task list. Use this to track multi-step "
        "work so the user sees what you intend to do. Tasks survive across "
        "sessions."
    ),
    parameters={
        "type": "object",
        "properties": {
            "subject": {"type": "string", "description": "Short imperative title (e.g. 'Run tests')."},
            "description": {"type": "string", "description": "Longer body explaining the task."},
            "active_form": {
                "type": "string",
                "description": "Present-continuous form for in-progress display (e.g. 'Running tests').",
            },
        },
        "required": ["subject"],
    },
    execute=_create,
)


TASK_UPDATE = Tool(
    name="task_update",
    description=(
        "Update a task's status or fields. Status: pending | in_progress | "
        "completed | deleted. Mark in_progress before starting, completed "
        "when finished. Do not pre-mark multiple tasks in_progress."
    ),
    parameters={
        "type": "object",
        "properties": {
            "task_id": {"type": "string"},
            "status": {"type": "string", "enum": ["pending", "in_progress", "completed", "deleted"]},
            "subject": {"type": "string"},
            "description": {"type": "string"},
            "active_form": {"type": "string"},
        },
        "required": ["task_id"],
    },
    execute=_update,
)


TASK_LIST = Tool(
    name="task_list",
    description="List all tasks (excluding deleted unless include_deleted=true).",
    parameters={
        "type": "object",
        "properties": {
            "include_deleted": {"type": "boolean", "default": False},
        },
    },
    execute=_list,
)
