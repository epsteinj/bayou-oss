"""Skill loader: reads ~/.bayou/skills/*.md files.

File format:
  ---
  name: code-review
  description: Run a focused code review on the current working dir
  ---

  You are doing a careful code review. Look for: <body of skill>...

Frontmatter is optional but recommended. If absent, the filename (without
.md) becomes the name and description.

A skill, when invoked via `/skill <name>`, gets prepended to the user's
next message as: "Use the {name} skill:\\n\\n{body}". The model treats it
as an extended task brief and proceeds with normal tool use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from bayou.config import BAYOU_DIR


def default_skills_dir() -> Path:
    return BAYOU_DIR / "skills"


@dataclass
class Skill:
    name: str
    description: str
    body: str
    source_path: Path


_FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.DOTALL)


def _parse_skill_file(path: Path) -> Skill | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return None
    m = _FRONTMATTER_RE.match(raw)
    meta: dict[str, str] = {}
    if m:
        for line in m.group(1).splitlines():
            if ":" in line:
                k, _, v = line.partition(":")
                meta[k.strip()] = v.strip()
        body = raw[m.end():].lstrip()
    else:
        body = raw.lstrip()
    name = meta.get("name") or path.stem
    description = meta.get("description") or name
    return Skill(name=name, description=description, body=body, source_path=path)


class SkillRegistry:
    """Loads skills from a directory; reloadable at runtime."""

    def __init__(self, skills_dir: Path | None = None):
        self.skills_dir = skills_dir or default_skills_dir()
        self.skills: dict[str, Skill] = {}

    def reload(self) -> int:
        """Re-read all skill files from disk. Returns the count loaded."""
        self.skills = {}
        if not self.skills_dir.exists():
            return 0
        for path in sorted(self.skills_dir.glob("*.md")):
            sk = _parse_skill_file(path)
            if sk:
                self.skills[sk.name] = sk
        return len(self.skills)

    def get(self, name: str) -> Skill | None:
        return self.skills.get(name)

    def list(self) -> list[Skill]:
        return list(self.skills.values())
