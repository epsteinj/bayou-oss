"""/skill — invoke or list user-defined skills.

  /skill              → list available skills
  /skill <name>       → inject the skill body into the next turn
  /skill <name> <arg> → append `arg` after the skill body as the task input
  /skill reload       → re-read ~/.bayou/skills/
"""

from __future__ import annotations

from bayou.commands.registry import SlashCommand


def _run(app, arg: str) -> str | None:
    reg = getattr(app, "skills", None)
    if reg is None:
        return "(skills not initialized — should not happen)"

    arg = arg.strip()
    if not arg:
        # List
        if not reg.list():
            return f"(no skills in {reg.skills_dir})"
        lines = [f"skills in {reg.skills_dir}:"]
        name_w = max(len(s.name) for s in reg.list()) + 2
        for s in reg.list():
            lines.append(f"  {s.name:<{name_w}}{s.description}")
        lines.append("")
        lines.append("usage: /skill <name> [extra arg…]")
        return "\n".join(lines)

    # First token is the skill name; rest (if any) is extra user input.
    name, _, rest = arg.partition(" ")
    if name == "reload":
        n = reg.reload()
        return f"reloaded {n} skill(s)"

    sk = reg.get(name)
    if sk is None:
        avail = ", ".join(s.name for s in reg.list()) or "(none)"
        return f"unknown skill: {name}  (available: {avail})"

    # Inject the skill body as a user message; the next turn will run it
    # immediately. Append `rest` if provided so the user can attach a task
    # ("/skill code-review look at bayou/app.py").
    body = sk.body if not rest else f"{sk.body}\n\n[TASK]: {rest}"
    msg = f"Use the **{sk.name}** skill:\n\n{body}"
    app.conv.add_user(msg)
    app.renderer.system(f"skill `{sk.name}` injected — running now")
    # Trigger a turn immediately (don't wait for next /input cycle).
    app._one_turn()
    app._autosave_new_messages()
    return None


SKILL = SlashCommand(
    name="skill",
    description="Invoke a user-defined skill (markdown file in ~/.bayou/skills/).",
    usage="/skill <name> [arg]  |  /skill reload  |  /skill",
    execute=_run,
)
