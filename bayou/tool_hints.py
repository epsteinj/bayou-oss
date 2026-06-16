"""Keyword-driven tool-use hints.

Pattern: deterministic regex matchers over the user's message. When a strong
indicator fires, we prepend a `[hint]` line before the user's text so even a
sloppy model has to consider the appropriate tool.

This is the safety net for open-weight models that aren't trained to
recognize "this question needs a tool" reliably. False positives are
preferable to false negatives — better to suggest the wrong tool than to
let the model answer a current-events question from 2023 memory.

To add or tune triggers: edit TRIGGERS below. Each trigger has:
  - patterns: list of regexes (case-insensitive)
  - hint:     the line to prepend
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class Trigger:
    patterns: tuple[re.Pattern, ...]
    hint: str

    def fires(self, text: str) -> bool:
        return any(p.search(text) for p in self.patterns)


def _re(*patterns: str) -> tuple[re.Pattern, ...]:
    return tuple(re.compile(p, re.IGNORECASE) for p in patterns)


TRIGGERS: list[Trigger] = [
    # Time-sensitive / current-state — should fire web_search
    Trigger(
        patterns=_re(
            r"\btoday\b",
            r"\bcurrently\b",
            r"\bright now\b",
            r"\bthis (week|month|year)\b",
            r"\blatest version\b",
            r"\bcurrent version\b",
            r"\bwho (is|won|leads|holds)\b",
            r"\bnews\b",
            r"\bstock price\b",
            r"\bweather\b",
            r"\brelease(d)? in (20\d\d)\b",
            r"\bin 20(2[5-9]|[3-9]\d)\b",  # any year 2025+
        ),
        hint="REMINDER: this question may be time-sensitive — call web_search BEFORE answering, do not rely on internal knowledge.",
    ),
    # Code structure / file content — should fire read/grep/glob
    Trigger(
        patterns=_re(
            r"\bwhat does (the\s+)?(file\s+)?[\w./_-]+\.(py|ts|tsx|js|jsx|go|rs|md|sh|json|yml|yaml|toml)\b",
            r"\bin (the\s+)?file [\w./_-]+",
            r"\bwhere (is|are) .+ (defined|declared|implemented|used)\b",
            r"\bwhich files? (use|import|reference|contain)\b",
            r"\bin (the\s+)?[\w./_-]+/ ?\b",  # "in src/", "in bayou/"
        ),
        hint="REMINDER: this question is about specific code or files — use grep / glob / read BEFORE answering, don't guess.",
    ),
    # System / runtime state — should fire bash
    Trigger(
        patterns=_re(
            r"\bdisk (space|usage)\b",
            r"\brunning processes\b",
            r"\bgit (status|log|diff|branch)\b",
            r"\bnpm |\bpnpm |\byarn |\buv |\bpip \b",
            r"\bdocker ps\b",
            r"\b(failing|passing) tests?\b",
            r"\benvironment variables?\b",
        ),
        hint="REMINDER: this is a question about runtime/system state — use bash to check the actual state BEFORE answering.",
    ),
]


def hint_for(user_text: str) -> str | None:
    """Return a single hint line to prepend to the user's message, or None
    if no trigger fires. We only emit ONE hint (the first matching one) to
    avoid stacking noise."""
    for t in TRIGGERS:
        if t.fires(user_text):
            return t.hint
    return None
