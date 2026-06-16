"""/schedule + /scheduled + /unschedule — timed reminders.

  /schedule 30m  remind me to check the V3 download
  /schedule 2h   look at the bench results
  /scheduled                          (list)
  /unschedule <id>                    (cancel one)

Format for <when>:
  N         — N seconds from now
  Ns        — N seconds
  Nm        — N minutes
  Nh        — N hours
  Nd        — N days
  HH:MM     — today at HH:MM (or tomorrow if past)
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timedelta

from bayou.commands.registry import SlashCommand


_RELATIVE_RE = re.compile(r"^(\d+)\s*([smhd])?$", re.IGNORECASE)
_CLOCK_RE = re.compile(r"^(\d{1,2}):(\d{2})$")


def _parse_when(s: str) -> float | None:
    """Return a unix timestamp, or None if unparseable."""
    s = s.strip().lower()
    now = time.time()
    m = _RELATIVE_RE.match(s)
    if m:
        n = int(m.group(1))
        unit = (m.group(2) or "s").lower()
        mult = {"s": 1, "m": 60, "h": 3600, "d": 86400}[unit]
        return now + n * mult
    m = _CLOCK_RE.match(s)
    if m:
        h, mi = int(m.group(1)), int(m.group(2))
        if not (0 <= h < 24 and 0 <= mi < 60):
            return None
        dt = datetime.now().replace(hour=h, minute=mi, second=0, microsecond=0)
        if dt.timestamp() <= now:
            dt = dt + timedelta(days=1)
        return dt.timestamp()
    return None


def _fmt_when(ts: float) -> str:
    delta = ts - time.time()
    if delta < 60:
        return f"in {int(delta)}s"
    if delta < 3600:
        return f"in {int(delta / 60)}m"
    if delta < 86400:
        return f"in {int(delta / 3600)}h"
    return f"in {int(delta / 86400)}d"


def _schedule(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        return "usage: /schedule <when> <message>\n  e.g. /schedule 30m  remind me to check tests"
    parts = arg.split(None, 1)
    when_str = parts[0]
    rest = parts[1] if len(parts) > 1 else ""
    fire_at = _parse_when(when_str)
    if fire_at is None:
        return f"could not parse <when>={when_str!r}. accepted: 30m, 2h, 1d, 13:30"
    if not rest:
        return "give me a message too. e.g. /schedule 30m remind me to check tests"
    item = app.scheduler.add(fire_at=fire_at, message=rest, description=rest[:60])
    return f"scheduled #{item.id} — will fire {_fmt_when(fire_at)}: {rest}"


def _scheduled(app, arg: str) -> str | None:
    items = app.scheduler.list_pending()
    if not items:
        return "(nothing scheduled)"
    lines = ["scheduled:"]
    for it in sorted(items, key=lambda i: i.fire_at):
        lines.append(f"  #{it.id}  {_fmt_when(it.fire_at):<8} {it.description}")
    return "\n".join(lines)


def _unschedule(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        return "usage: /unschedule <id>"
    if app.scheduler.remove(arg):
        return f"cancelled #{arg}"
    return f"no scheduled item with id={arg}"


SCHEDULE = SlashCommand(
    name="schedule",
    description="Schedule a reminder to fire after a delay.",
    usage="/schedule <when> <message>",
    execute=_schedule,
)

SCHEDULED = SlashCommand(
    name="scheduled",
    description="List pending scheduled reminders.",
    execute=_scheduled,
)

UNSCHEDULE = SlashCommand(
    name="unschedule",
    description="Cancel a scheduled reminder by id.",
    usage="/unschedule <id>",
    execute=_unschedule,
)
