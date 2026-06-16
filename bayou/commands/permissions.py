"""/allow, /deny, /permissions — tweak approval rules at runtime.

Rules live on the App's ApprovalContext.always_allow set. M3 keeps it
coarse: per-tool name only (no path/pattern matching yet — that's M5+).

  /allow <tool>   add a tool to the always-allow list
  /deny <tool>    remove from always-allow (so it confirms again)
  /allow all      always-allow every destructive tool this session
  /deny all       reset to default (every destructive tool prompts)
  /permissions    list current state
"""

from __future__ import annotations

from bayou.commands.registry import SlashCommand


def _allow(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        return "usage: /allow <tool>  (or 'all')"
    if arg == "all":
        for t in app.tools.list():
            app.approval.always_allow.add(t.name)
        return "always-allowed all tools this session"
    if app.tools.get(arg) is None:
        return f"unknown tool: {arg}"
    app.approval.always_allow.add(arg)
    return f"always-allowing {arg} this session (won't prompt again)"


def _deny(app, arg: str) -> str | None:
    arg = arg.strip()
    if not arg:
        return "usage: /deny <tool>  (or 'all')"
    if arg == "all":
        app.approval.always_allow.clear()
        return "cleared always-allow list — every destructive tool will prompt again"
    if arg in app.approval.always_allow:
        app.approval.always_allow.discard(arg)
        return f"will prompt again for {arg}"
    return f"{arg} was not on the always-allow list"


def _permissions(app, arg: str) -> str | None:
    lines = ["per-tool approval state:"]
    for t in app.tools.list():
        if not t.is_destructive:
            lines.append(f"  {t.name:<10}  safe (no prompt)")
        elif t.name in app.approval.always_allow:
            lines.append(f"  {t.name:<10}  ALLOWED (no prompt)")
        else:
            lines.append(f"  {t.name:<10}  destructive — prompts each time")
    if app.plan_mode:
        lines.append("")
        lines.append("plan mode is ON — every destructive tool is BLOCKED regardless of permissions")
    return "\n".join(lines)


ALLOW = SlashCommand(
    name="allow",
    description="Stop prompting for a destructive tool this session.",
    usage="/allow <tool>",
    execute=_allow,
)


DENY = SlashCommand(
    name="deny",
    description="Resume prompting for a previously-allowed tool.",
    usage="/deny <tool>",
    execute=_deny,
)


PERMISSIONS = SlashCommand(
    name="permissions",
    description="Show current per-tool approval state.",
    execute=_permissions,
)
