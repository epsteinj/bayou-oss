"""Tool-call hooks: shell scripts that fire pre/post a tool execution.

Config at ~/.bayou/hooks.json:

  {
    "before_tool_call": [
      {"matcher": "write|edit", "command": "~/.bayou/hooks/check_writes.sh"}
    ],
    "after_tool_call": [
      {"matcher": ".*", "command": "~/.bayou/hooks/log.sh"}
    ]
  }

Hook contract:
  - bayou writes a JSON event to the hook's stdin
  - JSON shape (before): {"phase":"before","tool":"write","args":{...}}
  -                (after): {"phase":"after","tool":"write","args":{...},"result":"…","is_error":false}
  - exit 0  → allow / continue
  - exit !=0 → block (for `before`), or just record (for `after`).
      stderr is captured and surfaced as the block reason / hook output.

Matchers are regexes over the tool name. A hook fires if matcher.search(name).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from bayou.config import BAYOU_DIR


HOOKS_CONFIG_FILE = BAYOU_DIR / "hooks.json"
HOOK_TIMEOUT_S = 10


@dataclass
class HookSpec:
    matcher: re.Pattern
    command: str
    raw_matcher: str

    def matches(self, tool_name: str) -> bool:
        return bool(self.matcher.search(tool_name))


@dataclass
class HookOutcome:
    """Result of running a single hook."""
    allow: bool = True  # only meaningful for `before` phase
    message: str = ""   # stderr / stdout, surfaced to user


def load_hook_config(path: Path | None = None) -> dict[str, list[HookSpec]]:
    """Read hooks.json into {phase -> list[HookSpec]}."""
    path = path or HOOKS_CONFIG_FILE
    out: dict[str, list[HookSpec]] = {"before_tool_call": [], "after_tool_call": []}
    if not path.exists():
        return out
    try:
        data = json.loads(path.read_text())
    except Exception:
        return out
    for phase in ("before_tool_call", "after_tool_call"):
        for entry in data.get(phase, []) or []:
            try:
                matcher_raw = entry.get("matcher", ".*")
                pat = re.compile(matcher_raw)
                cmd = entry["command"]
            except (re.error, KeyError):
                continue
            out[phase].append(HookSpec(matcher=pat, command=cmd, raw_matcher=matcher_raw))
    return out


class HookManager:
    """Runs hooks at the right phase and aggregates outcomes."""

    def __init__(self, hooks: dict[str, list[HookSpec]] | None = None):
        self.hooks = hooks if hooks is not None else load_hook_config()

    def before(self, tool_name: str, args: dict) -> HookOutcome:
        """Run every matching before-hook. If any exits non-zero, block."""
        for spec in self.hooks.get("before_tool_call", []):
            if not spec.matches(tool_name):
                continue
            outcome = self._run_hook(spec, {
                "phase": "before",
                "tool": tool_name,
                "args": args,
            })
            if not outcome.allow:
                return outcome
        return HookOutcome(allow=True)

    def after(self, tool_name: str, args: dict, result: str, is_error: bool) -> HookOutcome:
        """Run every matching after-hook. Exit codes are advisory only here."""
        for spec in self.hooks.get("after_tool_call", []):
            if not spec.matches(tool_name):
                continue
            self._run_hook(spec, {
                "phase": "after",
                "tool": tool_name,
                "args": args,
                "result": result,
                "is_error": is_error,
            })
        return HookOutcome(allow=True)

    def _run_hook(self, spec: HookSpec, payload: dict[str, Any]) -> HookOutcome:
        cmd = os.path.expanduser(spec.command)
        try:
            proc = subprocess.run(
                cmd,
                shell=True,
                input=json.dumps(payload),
                capture_output=True,
                text=True,
                timeout=HOOK_TIMEOUT_S,
                executable="/bin/zsh",
            )
        except subprocess.TimeoutExpired:
            return HookOutcome(allow=False, message=f"hook timeout: {cmd}")
        except Exception as e:
            return HookOutcome(allow=True, message=f"hook crashed: {type(e).__name__}: {e}")

        # exit 0 allows; non-zero blocks (only material for `before` phase).
        if proc.returncode == 0:
            return HookOutcome(allow=True, message=(proc.stdout or "").strip())
        reason = (proc.stderr or proc.stdout or "(no message)").strip()
        return HookOutcome(allow=False, message=f"blocked by hook ({spec.raw_matcher!r}): {reason}")
