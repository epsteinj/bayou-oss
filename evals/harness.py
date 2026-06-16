"""Drive the real App loop over a task and collect telemetry.

We construct the actual `bayou.app.App` (so we're testing the real harness,
not a reimplementation), feed it scripted or model-generated turns, and
inspect what happened: which tool calls ran, which were rejected as invalid,
whether the turn completed, and the final assistant text. Assertions then run
against that telemetry plus the task's working directory.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable


# --- silence + headless patching ---------------------------------------------

class _Silent:
    """A renderer/console stand-in: every attribute access returns a no-op
    callable, so App's many renderer.* calls produce no output during evals."""
    def __getattr__(self, _name):
        return lambda *a, **k: None


class _DummyInput:
    """Replaces prompt_toolkit Input so App construction needs no TTY. We feed
    user turns directly into the conversation, never calling read()."""
    def __init__(self, *a, **k): ...
    def read(self, *a, **k): return None


@dataclass
class ToolEvent:
    name: str
    args: Any
    is_error: bool
    content: str

    @property
    def kind(self) -> str:
        c = self.content
        if not self.is_error:
            return "ok"
        if c.startswith("INVALID ARGUMENTS"):
            return "invalid_args"
        if c.startswith("TOOL CRASH"):
            return "crash"
        if c.startswith("ERROR: unknown tool"):
            return "unknown_tool"
        if "BLOCKED BY PLAN MODE" in c:
            return "plan_blocked"
        if c.startswith("REPEATED CALL"):
            return "repeated"
        if c.startswith("SKIPPED"):
            return "skipped_dup"
        return "error"


@dataclass
class TaskCtx:
    """What assertions get. Read-only view of how the task played out."""
    workdir: Path
    tool_events: list[ToolEvent]
    final_text: str
    n_turns: int
    messages: list[tuple[str, str]] = field(default_factory=list)  # (role, content)

    def called(self, name: str) -> bool:
        return any(t.name == name for t in self.tool_events)

    def ran_ok(self, name: str) -> bool:
        return any(t.name == name and not t.is_error for t in self.tool_events)

    def file(self, rel: str) -> str | None:
        p = self.workdir / rel
        return p.read_text() if p.exists() else None

    def has_elision(self) -> bool:
        return any(c.startswith("[elided") for _, c in self.messages)

    def last_tool_content(self) -> str:
        for role, c in reversed(self.messages):
            if role == "tool":
                return c
        return ""


@dataclass
class TaskResult:
    task_id: str
    passed: bool
    assertions: list[tuple[str, bool]]
    ctx: TaskCtx
    error: str | None = None


def run_task(task, backend, *, validate: bool = True, recover: bool = True,
             detect_repeats: bool = True, compact: bool = True,
             abort_skips: bool = True, recover_oom: bool = True,
             plan_mode: bool = False, close_backend: bool = True) -> TaskResult:
    """Run one task against `backend`; return its TaskResult.

    `close_backend=False` keeps the backend alive across tasks — essential in
    real-model mode so the 15 GB model isn't reloaded per task.
    """
    import bayou.app as appmod
    from bayou.app import App, AppOptions
    from bayou.tools import ToolRegistry  # noqa: F401  (ensures package import)
    from bayou.tools.registry import default_registry

    # Headless: swap Input for a dummy so App() needs no terminal.
    orig_input = appmod.Input
    appmod.Input = _DummyInput

    prev_cwd = os.getcwd()
    workdir = Path(tempfile.mkdtemp(prefix=f"bayou-eval-{task.id}-"))
    tool_events: list[ToolEvent] = []
    app = None
    err = None
    n_turns = 0
    final_text = ""

    try:
        os.chdir(workdir)
        if task.setup:
            task.setup(workdir)

        tools = default_registry()
        opts = AppOptions(
            auto_approve=True,            # no interactive approval in evals
            validate_tool_args=validate,
            recover_parse_errors=recover,
            detect_repeats=detect_repeats,
            compact=compact,
            abort_skips_pending_tools=abort_skips,
            recover_oom=recover_oom,
            max_tool_loops=getattr(task, "max_loops", 8),
        )
        for k, v in getattr(task, "opt_overrides", {}).items():
            setattr(opts, k, v)
        app = App(backend, tools, opts)
        app.renderer = _Silent()
        app.console = _Silent()
        app.plan_mode = plan_mode
        # Let a scripted ("abort",) step trip the App's abort flag.
        if hasattr(backend, "abort_setter"):
            backend.abort_setter = lambda: setattr(app, "_abort_current", True)

        # Capture every tool result the model sees. We hook add_tool_result
        # (not _execute_tool_call) because the harness also produces results
        # WITHOUT executing — invalid-args rejections, repeat/skip guards — and
        # those flow only through here. This is the single choke point.
        orig_add = app.conv.add_tool_result

        def _wrapped_add(res):
            tool_events.append(ToolEvent(
                name=res.name, args=None,
                is_error=res.is_error, content=res.content,
            ))
            return orig_add(res)
        app.conv.add_tool_result = _wrapped_add  # type: ignore[method-assign]

        for msg in task.user_messages:
            app.conv.add_user(msg)
            app._one_turn()
            n_turns += 1

        # Final assistant text = last assistant message content.
        for m in reversed(app.conv.messages):
            if m.role == "assistant":
                final_text = m.content or ""
                break

    except Exception as e:  # harness/task error — record, don't crash the suite
        import traceback
        err = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"
    finally:
        if app is not None:
            try: app.scheduler.stop()
            except Exception: pass
            if close_backend:
                try: app.backend.close()
                except Exception: pass
        os.chdir(prev_cwd)
        appmod.Input = orig_input

    conv_messages = []
    if app is not None:
        conv_messages = [(m.role, m.content or "") for m in app.conv.messages]
    ctx = TaskCtx(workdir=workdir, tool_events=tool_events,
                  final_text=final_text, n_turns=n_turns, messages=conv_messages)

    assertion_results: list[tuple[str, bool]] = []
    if err is None:
        for name, fn in task.assertions:
            try:
                assertion_results.append((name, bool(fn(ctx))))
            except Exception as e:
                assertion_results.append((f"{name} (raised {type(e).__name__})", False))
    passed = err is None and all(ok for _, ok in assertion_results) and bool(assertion_results)

    # Cleanup tmp dir (leave it on failure for debugging if BAYOU_EVAL_KEEP set).
    if passed or not os.environ.get("BAYOU_EVAL_KEEP"):
        shutil.rmtree(workdir, ignore_errors=True)

    return TaskResult(task_id=task.id, passed=passed,
                      assertions=assertion_results, ctx=ctx, error=err)


@dataclass
class Task:
    id: str
    user_messages: list[str]
    assertions: list[tuple[str, Callable[[TaskCtx], bool]]]
    # scripted-mode model behavior; ignored when run against a real backend.
    script: list[list[tuple[str, Any]]] = field(default_factory=list)
    setup: Callable[[Path], None] | None = None
    plan_mode: bool = False
    max_loops: int = 8
    requires_model: bool = False  # True → only meaningful with --real
    opt_overrides: dict = field(default_factory=dict)  # AppOptions to override
