"""Streaming renderer — Claude-Code-style activity UI.

Pattern:
  - While the assistant is generating but hasn't emitted text yet:
    show a spinner + active-form verb ("Thinking…", "Searching…").
  - When tokens arrive, the spinner cell flips to live markdown rendering.
  - Tool calls + results are compact one-line "⏵" / "⎿" entries inline
    with the conversation, not boxed panels.
  - At the bottom, a dim footer with token count + t/s.
  - The final assistant text is rendered as plain markdown in the
    scrollback — no redundant "(formatted)" panel.

The goal: a feed that reads as activity log + final response, not a
sequence of color-blocked boxes.
"""

from __future__ import annotations

import random
import time
from typing import Any

from rich.console import Console, Group, RenderableType
from rich.live import Live
from rich.markdown import Markdown
from rich.panel import Panel
from rich.syntax import Syntax
from rich.text import Text

from bayou.ui.diff import is_unified_diff, render_diff, split_edit_result
from bayou.ui.highlight import language_for_tool_args


REFRESH_HZ = 12

# Verbs used while the model is generating but no text has emerged yet.
# We pick one per assistant turn so it doesn't feel mechanical.
WAITING_VERBS = (
    "Thinking",
    "Pondering",
    "Considering",
    "Working",
    "Reasoning",
    "Composing",
    "Brewing",
    "Crafting",
    "Deliberating",
    "Analyzing",
    "Reflecting",
    "Computing",
    "Plotting",
    "Mulling",
)

# Per-tool active-form verbs shown when we transition to a tool call.
TOOL_ACTIVE_FORM = {
    "bash": "Running shell",
    "read": "Reading file",
    "write": "Writing file",
    "edit": "Editing file",
    "ls": "Listing directory",
    "grep": "Searching code",
    "glob": "Finding files",
    "web_search": "Searching web",
    "web_fetch": "Fetching page",
    "task_create": "Adding task",
    "task_update": "Updating task",
    "task_list": "Listing tasks",
    "agent": "Spawning subagent",
    "ask_user": "Asking you",
}

# Braille spinner — feels alive without being noisy.
SPINNER = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"


def _short(v: Any, n: int = 60) -> str:
    s = repr(v) if not isinstance(v, str) else v
    if len(s) > n:
        s = s[: n - 1] + "…"
    return s


class Renderer:
    def __init__(self, console: Console | None = None, verbose: bool = False):
        self.console = console or Console()
        self._live: Live | None = None
        self._buf = ""
        self._gen_t0: float | None = None
        self._gen_tokens = 0
        self._verb = "Thinking"
        self._spinner_step = 0
        # When False (default), tool results render as one-line status —
        # the user sees the agent *act*, not the agent's plumbing. The
        # model still receives the full content. Toggle via /verbose.
        self.verbose = verbose

    # ---------- assistant streaming ----------

    def assistant_start(self) -> None:
        """Begin a Live region for the next assistant chunk."""
        self._buf = ""
        self._gen_t0 = time.perf_counter()
        self._gen_tokens = 0
        self._verb = random.choice(WAITING_VERBS)
        self._spinner_step = 0
        self._thinking_active = False
        self._thinking_chars = 0
        self._live = Live(
            self._build_renderable(),
            console=self.console,
            refresh_per_second=REFRESH_HZ,
            transient=False,
        )
        self._live.start()

    def assistant_thinking(self, text: str) -> None:
        """Streamed reasoning chunk — count toward a 'thinking' status but
        don't pollute the response panel."""
        self._thinking_active = True
        self._thinking_chars += len(text)
        if self._live is not None:
            self._live.update(self._build_renderable())

    def assistant_thinking_start(self) -> None:
        self._thinking_active = True
        if self._live is not None:
            self._live.update(self._build_renderable())

    def assistant_thinking_end(self) -> None:
        self._thinking_active = False
        if self._live is not None:
            self._live.update(self._build_renderable())

    def assistant_token(self, text: str) -> None:
        self._buf += text
        # Rough token count via whitespace splits — exact count isn't UX-critical.
        self._gen_tokens += max(1, len(text.split()))
        if self._live is not None:
            self._live.update(self._build_renderable())

    def assistant_end(self) -> None:
        """Finalize the Live region: leave the final markdown in scrollback."""
        if self._live is not None:
            try:
                self._live.update(self._build_renderable(final=True), refresh=True)
            finally:
                self._live.stop()
                self._live = None
        self._buf = ""

    def _build_renderable(self, final: bool = False) -> RenderableType:
        if self._buf.strip():
            # We have content — render markdown live, with a quiet footer.
            elapsed = time.perf_counter() - (self._gen_t0 or 0)
            tps = self._gen_tokens / elapsed if elapsed > 0 else 0.0
            body: RenderableType = Markdown(self._buf)
            if final or elapsed < 0.3:
                return body
            footer = Text(
                f"  {self._gen_tokens}t · {tps:.0f} t/s", style="dim italic"
            )
            return Group(body, footer)
        # No text yet — spinner + waiting verb. If the model is currently
        # in a <think> block, swap the verb to 'Thinking' and report
        # how much reasoning has streamed.
        elapsed = time.perf_counter() - (self._gen_t0 or 0)
        self._spinner_step += 1
        ch = SPINNER[self._spinner_step % len(SPINNER)]
        ela = f"  ({elapsed:.0f}s)" if elapsed >= 1 else ""
        if getattr(self, "_thinking_active", False):
            chars = getattr(self, "_thinking_chars", 0)
            chars_str = f"  ({chars} chars)" if chars > 0 else ""
            return Text(f"{ch} Thinking…{chars_str}{ela}", style="cyan dim")
        return Text(f"{ch} {self._verb}…{ela}", style="cyan")

    # ---------- tool call + result ----------

    def _pause_live(self) -> bool:
        if self._live is not None:
            self._live.stop()
            return True
        return False

    def _resume_live(self) -> None:
        if self._live is not None:
            # Re-prime with current state (in case we got text mid-pause).
            self._live = Live(
                self._build_renderable(),
                console=self.console,
                refresh_per_second=REFRESH_HZ,
                transient=False,
            )
            self._live.start()

    def tool_call(self, name: str, args: dict) -> None:
        paused = self._pause_live()
        verb = TOOL_ACTIVE_FORM.get(name, name)
        # Pick the most "speakable" arg if present.
        arg_blurb = self._tool_arg_blurb(name, args)
        line = Text()
        line.append("⏵ ", style="bold cyan")
        line.append(verb, style="cyan")
        if arg_blurb:
            line.append(f"  {arg_blurb}", style="dim")
        self.console.print(line)
        if paused:
            self._resume_live()

    def _tool_arg_blurb(self, name: str, args: dict) -> str:
        # Pick a representative arg for the inline blurb.
        if name in ("read", "write", "edit", "ls"):
            return _short(args.get("path", ""), 60)
        if name == "bash":
            return _short(args.get("command", ""), 60)
        if name in ("grep", "glob"):
            return _short(args.get("pattern", ""), 60)
        if name == "web_search":
            return _short(args.get("query", ""), 60)
        if name == "web_fetch":
            return _short(args.get("url", ""), 60)
        if name == "agent":
            sa = args.get("subagent_type", "")
            pr = _short(args.get("prompt", ""), 40)
            return f"{sa}: {pr}"
        if name in ("task_create", "task_update"):
            return _short(args.get("subject") or args.get("status") or "", 60)
        return ""

    def tool_result(
        self,
        name: str,
        content: str,
        is_error: bool = False,
        tool_args: dict | None = None,
    ) -> None:
        paused = self._pause_live()
        try:
            self._render_result(name, content, is_error, tool_args or {})
        finally:
            if paused:
                self._resume_live()

    def _render_result(self, name: str, content: str, is_error: bool, tool_args: dict) -> None:
        # Code-writing tools (edit/write) still show their diff/result —
        # those represent actual changes to the user's files.
        if name == "edit" and is_unified_diff(content):
            summary, diff_text = split_edit_result(content)
            self._print_continuation(summary, style="green")
            if diff_text:
                self.console.print(render_diff(diff_text))
            return

        # Errors always show a brief explanation so the user can intervene.
        if is_error:
            first_line = content.strip().splitlines()[0] if content.strip() else "(empty)"
            self._print_continuation(_short(first_line, 120), style="red")
            return

        # Default (verbose=False): compact status. The model sees the full
        # content; the user just sees that the action happened.
        if not self.verbose:
            self._print_continuation(self._compact_status(name, content, tool_args), style="green")
            return

        # Verbose: full preview with optional syntax highlighting.
        first_line = content.strip().splitlines()[0] if content.strip() else ""
        rest = content.strip().splitlines()[1:] if content.strip() else []
        preview = _short(first_line, 100)
        extra = f"  (+{len(rest)} more lines)" if rest else ""
        self._print_continuation(preview + extra, style="green")
        if len(content) > 200 and rest:
            lang = language_for_tool_args(name, tool_args)
            display = "\n".join([first_line] + rest)
            display = display if len(display) <= 1200 else display[:1200] + "\n…"
            try:
                rendered: RenderableType = (
                    Syntax(display, lang, line_numbers=False, theme="monokai", word_wrap=True)
                    if lang
                    else Text(display, style="dim")
                )
                self.console.print(rendered)
            except Exception:
                self.console.print(Text(display, style="dim"))

    def _compact_status(self, name: str, content: str, tool_args: dict) -> str:
        """Return a 1-line summary of a successful tool result. The exact
        words vary by tool to give the user a sense of *what happened*
        without spamming the content."""
        n_lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        n_chars = len(content)
        if name == "bash":
            # bash result includes "[exit N]" — extract for status.
            if "[exit 0]" in content:
                return f"ok ({n_lines} lines)"
            if "[exit " in content:
                exit_part = content.rsplit("[exit ", 1)[-1].split("]")[0]
                return f"exit {exit_part} ({n_lines} lines)"
            return f"done ({n_lines} lines)"
        if name == "read":
            path = tool_args.get("path", "")
            return f"read {path} ({n_lines} lines)"
        if name == "write":
            return content.strip().splitlines()[0] if content.strip() else "wrote"
        if name == "ls":
            return f"{n_lines} entries"
        if name == "grep":
            if content.startswith("(no matches"):
                return "no matches"
            return f"{n_lines} matches"
        if name == "glob":
            if content.startswith("(no matches"):
                return "no matches"
            return f"{n_lines} paths"
        if name == "web_search":
            # web_search output starts with "# Search: …" then numbered hits.
            import re as _re
            hits = len(_re.findall(r"^\s*\d+\.\s", content, _re.MULTILINE))
            return f"{hits} results"
        if name == "web_fetch":
            return f"fetched ({n_chars:,} chars)"
        if name.startswith("task_"):
            first = content.strip().splitlines()[0] if content.strip() else ""
            return _short(first, 80)
        if name == "agent":
            return f"subagent done ({n_chars:,} chars)"
        if name.startswith("mcp__"):
            return f"ok ({n_chars:,} chars)"
        # Fallback: first line.
        first = content.strip().splitlines()[0] if content.strip() else "ok"
        return _short(first, 80)

    def _print_continuation(self, text: str, style: str = "dim") -> None:
        line = Text()
        line.append("  ⎿ ", style="dim")
        line.append(text, style=style)
        self.console.print(line)

    # ---------- misc ----------

    def system(self, text: str) -> None:
        paused = self._pause_live()
        self.console.print(f"[dim]{text}[/dim]")
        if paused:
            self._resume_live()

    def user_prompt_label(self) -> None:
        self.console.print("[bold magenta]› [/bold magenta]", end="")
