"""Bayou main loop.

  while True:
      read user input
      while True:  # tool loop
          stream assistant
          if tool_calls in this turn:
              execute each (with approval gate for destructive tools)
              feed results back
              continue
          else:
              break  # turn over, wait for next user input
"""

from __future__ import annotations

import os
import signal
import sys
from dataclasses import dataclass
from typing import Any

from rich.console import Console

from bayou.commands import CommandRegistry, default_registry as default_command_registry
from bayou.hooks import HookManager
from bayou.scheduler import Scheduler
from bayou.skills import SkillRegistry
from bayou.config import BAYOU_DIR, SESSIONS_DIR
from bayou.conversation import (
    Conversation,
    Message,
    SessionWriter,
    ToolCall,
    ToolResult,
    new_session_id,
)
from bayou.model import Backend, StreamEvent
from bayou.tool_hints import hint_for
from bayou.tools import ToolContext, ToolRegistry
from bayou.ui import Renderer, confirm_destructive
from bayou.ui.approval import ApprovalContext
from bayou.ui.input import Input


DEFAULT_SYSTEM_PROMPT = (
    "You are bayou, a local AI coding agent on the user's Mac. You have tools "
    "for shell, file ops, web search, and code search. Be concise; summarize "
    "what you did at the end, then stop calling tools.\n\n"
    "WHEN TO USE TOOLS (not your internal knowledge):\n"
    "  - Current events, who currently holds a position, recent versions, "
    "anything time-sensitive  →  web_search (then web_fetch the best URL)\n"
    "  - File contents, code structure, 'what does X.py do', 'where is Y "
    "defined'  →  read / grep / glob\n"
    "  - System state, build output, test runs, package install, git status  "
    "→  bash\n"
    "  - Reading a specific URL the user mentioned  →  web_fetch directly\n\n"
    "Your training data is stale; treat factual claims about the world as "
    "needing verification unless they're trivially derivable from the "
    "conversation or local files."
)


# Date-free stale-knowledge note. The actual date is volatile and lives in the
# session-context suffix instead — keeping this part of the prefix stable.
STALE_KNOWLEDGE_NOTE = (
    "\n\nYour training data has a knowledge cutoff well before today. For ANY "
    "question about current events, recent versions, who currently holds a "
    "position, or anything time-sensitive, USE the web_search tool — do not "
    "answer from internal knowledge, which is stale."
)

# Marker that begins the volatile suffix. Everything BEFORE it is the stable,
# cacheable system prefix; everything from it on changes turn-to-turn.
SESSION_CONTEXT_MARKER = "\n\n---\n[session context]\n"


def _truncate_tool_result(content: str, cap: int) -> str:
    """Cap a tool result for the model, cutting at LINE boundaries rather than
    mid-line so we don't hand back a half-token or a split JSON/log line. Keeps
    a large head (most tool output is most useful at the top) plus a small tail
    (often the summary / exit status). cap<=0 disables truncation."""
    if not cap or cap <= 0 or len(content) <= cap:
        return content

    tail_budget = 200
    head_budget = max(0, cap - tail_budget - 200)  # room for the marker line

    head = content[:head_budget]
    nl = head.rfind("\n")
    if nl > head_budget // 2:        # snap head back to a line end (if not too lossy)
        head = head[:nl]

    tail = content[-tail_budget:]
    nl2 = tail.find("\n")
    if 0 <= nl2 < tail_budget // 2:  # snap tail forward to a line start
        tail = tail[nl2 + 1:]

    omitted = len(content) - len(head) - len(tail)
    return (
        f"{head}\n…[truncated {omitted} chars at a line boundary; narrow the "
        f"args, use offset/limit, or grep a tighter pattern]…\n{tail}"
    )


def _canon_args(args) -> str:
    """Stable string form of tool arguments for repeat detection — order-
    independent so {a:1,b:2} and {b:2,a:1} are the same call."""
    import json
    try:
        return json.dumps(args, sort_keys=True, default=str)
    except Exception:
        return repr(args)


def _parse_error_feedback(errors: list[str]) -> str:
    """Compose a correction message for malformed tool calls, fed back as a
    user turn so the model re-issues them in valid form."""
    joined = "\n".join(f"  - {e}" for e in errors)
    return (
        "[bayou] Your previous response contained a tool call that could not "
        "be parsed:\n" + joined + "\n\nRe-issue it as a SINGLE well-formed "
        "block: <tool_call>{\"name\": \"<tool>\", \"arguments\": {…}}</tool_call> "
        "with valid JSON arguments. Do not add prose inside the tags."
    )


@dataclass
class AppOptions:
    max_tokens_per_turn: int = 1024
    max_tool_loops: int = 16
    auto_approve: bool = False
    # Validate tool-call arguments against each tool's schema before running.
    # Off → bad args reach tool.run as-is (stack traces / wrong calls); on →
    # the model gets a precise, correctable error. Toggle exists so evals can
    # measure the delta. Default on.
    validate_tool_args: bool = True
    # When the model emits a <tool_call> the parser can't decode, feed it back
    # as a correction and keep looping instead of silently ending the turn.
    # Toggle exists so evals can measure the delta. Default on.
    recover_parse_errors: bool = True
    # Detect when the model re-issues the SAME (name, arguments) tool call:
    #  - a destructive call already executed this turn is NOT re-run (no double
    #    state change);
    #  - any call issued more than `max_identical_calls` times gets a
    #    corrective result and ends the turn, instead of burning tool loops.
    detect_repeats: bool = True
    max_identical_calls: int = 3
    # Context-budget compaction: when the conversation's estimated token count
    # exceeds max_context_tokens, elide the content of OLD tool results (then
    # truncate old long turns) — preserving message structure and the most
    # recent `keep_recent_messages`. Stops long agent sessions overflowing the
    # local model's context. Token estimate is char-based (chars_per_token).
    compact: bool = True
    max_context_tokens: int = 16000
    keep_recent_messages: int = 6
    chars_per_token: int = 4
    # On a mid-generation abort (Ctrl-C), drop tool calls parsed before the
    # abort instead of executing them. Toggle exists so evals can measure it.
    abort_skips_pending_tools: bool = True
    # Run multiple side-effect-free (parallel_safe) tool calls in one turn
    # concurrently. Results are still recorded in the model's original order.
    parallel_tools: bool = True
    # On a mid-turn Metal OOM, halve the context budget + drop the KV cache and
    # retry the turn once, instead of just ending it. Toggle for evals.
    recover_oom: bool = True
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    # Hard cap on the bytes of a tool result that get fed BACK to the model.
    # The renderer truncates for display separately. This cap prevents a
    # single 50 KB web_fetch from blowing up the next turn's prefill memory.
    max_tool_result_bytes: int = 12000


class App:
    def __init__(
        self,
        backend: Backend,
        tools: ToolRegistry,
        options: AppOptions | None = None,
        commands: CommandRegistry | None = None,
    ):
        self.backend = backend
        self.tools = tools
        self.options = options or AppOptions()
        self.console = Console()
        self.renderer = Renderer(self.console)
        self.approval = ApprovalContext()
        self._commands = commands or default_command_registry()
        if self.options.auto_approve:
            # Auto-allow every tool by name, so destructive prompts are skipped.
            for t in self.tools.list():
                self.approval.always_allow.add(t.name)
        self.plan_mode = False
        self.conv = Conversation(system=self._build_system_prompt())
        # Single-shot Ctrl-C → abort current generation; double Ctrl-C → exit.
        self._abort_current = False
        signal.signal(signal.SIGINT, self._on_sigint)

        # Auto-save: every conversation lives in a session file by default.
        # Each turn appends incrementally so a crash doesn't lose history.
        self._session_id = new_session_id()
        self._session_path = SESSIONS_DIR / f"auto-{self._session_id}.jsonl"
        self._session_writer: SessionWriter | None = None
        self._persisted_count = 0  # messages already on disk

        # Input: history-aware prompt with slash-command completion.
        self._input = Input(
            history_file=BAYOU_DIR / "history",
            slash_commands=[c.name for c in self._commands.list()],
        )

        # M7: skills, hooks, scheduler.
        self.skills = SkillRegistry()
        self.skills.reload()
        self.hooks = HookManager()
        self.scheduler = Scheduler()
        self.scheduler.start()

    def _on_sigint(self, signum, frame):  # noqa
        self._abort_current = True

    def stable_system_prefix(self) -> str:
        """The byte-stable part of the system prompt. Contains NO volatile data
        (no date, cwd, or plan state) so its token prefix stays cached across
        turns AND across launches — instead of cold-prefilling every time the
        cwd or plan state changes. The persisted KV
        cache is keyed on this prefix, so keeping it stable is what makes a
        relaunch skip the ~11s cold prefill."""
        return (
            self.options.system_prompt
            + STALE_KNOWLEDGE_NOTE
        )

    def _volatile_context(self) -> str:
        """The turn-varying suffix: date, cwd, plan mode. Placed AFTER the
        stable prefix so a change here only re-prefills from this point on,
        never the (large) stable preamble."""
        import datetime

        today = datetime.date.today().isoformat()
        parts = [
            SESSION_CONTEXT_MARKER,
            f"Today is {today}.",
            f"\nWorking directory: {os.getcwd()}",
        ]
        if self.plan_mode:
            from bayou.commands.plan import PLAN_MODE_SUFFIX
            parts.append(PLAN_MODE_SUFFIX)
        return "".join(parts)

    def _build_system_prompt(self) -> str:
        """Stable prefix + volatile suffix. The split is what keeps the KV
        cache warm — see stable_system_prefix()."""
        return self.stable_system_prefix() + self._volatile_context()

    def _refresh_system_prompt(self) -> None:
        """Update the first (system) message in-place so the next backend
        call sees the current cwd + plan mode state."""
        sp = self._build_system_prompt()
        if self.conv.messages and self.conv.messages[0].role == "system":
            self.conv.messages[0].content = sp
        else:
            from bayou.conversation import Message
            self.conv.messages.insert(0, Message(role="system", content=sp))

    def _read_user_input(self) -> str | None:
        """Read one user turn from prompt_toolkit (history + slash completion).
        Returns None on EOF."""
        return self._input.read(plan_mode=self.plan_mode)

    def _ensure_session_writer(self) -> SessionWriter:
        if self._session_writer is None:
            header = {
                "session_id": self._session_id,
                "system_prompt": self.options.system_prompt,
                "model_dir": str(getattr(self.backend, "model_dir", "?")),
            }
            self._session_writer = SessionWriter(self._session_path, header)
        return self._session_writer

    def _autosave_new_messages(self) -> None:
        """Append any newly-added conversation messages to the session file.
        Skips system messages — the header carries the prompt."""
        if self._session_writer is None:
            self._ensure_session_writer()
        writer = self._session_writer
        for m in self.conv.messages[self._persisted_count:]:
            if m.role != "system":
                writer.append(m)
        self._persisted_count = len(self.conv.messages)

    def _execute_tool_call(self, call: ToolCall) -> ToolResult:
        tool = self.tools.get(call.name)
        if tool is None:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"ERROR: unknown tool {call.name!r}",
                is_error=True,
            )

        # Validate arguments BEFORE the approval gate or execution. Catching a
        # malformed call here turns a downstream stack trace (or a wrong-but-
        # runnable destructive call) into a precise, correctable message — the
        # single biggest reliability lever for a local model's tool use.
        if self.options.validate_tool_args:
            from bayou.tools.validate import validate_arguments
            ok, why = validate_arguments(tool.parameters, call.arguments)
            if not ok:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content=(
                        f"INVALID ARGUMENTS for {call.name}: {why} "
                        f"Re-issue the call as a single "
                        f"<tool_call>{{\"name\": \"{call.name}\", \"arguments\": {{…}}}}</tool_call>."
                    ),
                    is_error=True,
                )
        # Plan mode: auto-reject every destructive tool with a clear message
        # the model can act on (investigate further, propose a plan).
        if self.plan_mode and tool.is_destructive:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=(
                    "BLOCKED BY PLAN MODE: this tool would modify state. "
                    "Use read/grep/ls/glob to investigate, then propose a "
                    "concrete plan in plain text. The user will exit plan "
                    "mode when ready to execute."
                ),
                is_error=True,
            )
        if tool.is_destructive and not self.options.auto_approve:
            allow, cancel = confirm_destructive(call.name, call.arguments, self.approval, self.console)
            if cancel:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content="USER CANCELLED THIS TURN — stop and ask for guidance.",
                    is_error=True,
                )
            if not allow:
                return ToolResult(
                    tool_call_id=call.id,
                    name=call.name,
                    content="USER DECLINED THIS TOOL CALL — pick a different approach.",
                    is_error=True,
                )

        # Pre-tool hook: can block the call.
        try:
            before = self.hooks.before(call.name, call.arguments)
        except Exception as e:
            before = None
            self.renderer.system(f"[hook crashed: {type(e).__name__}: {e}]")
        if before is not None and not before.allow:
            return ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"BLOCKED BY HOOK: {before.message}",
                is_error=True,
            )

        try:
            ctx = ToolContext(app=self)
            content = tool.run(call.arguments, ctx)
            # Cap model-facing result size so a huge web_fetch / bash output
            # doesn't blow up the next turn's prefill memory. A tool may set
            # its own cap (max_result_chars): a positive int overrides the
            # default; 0 means "I bound my own output, don't re-truncate".
            cap = self.options.max_tool_result_bytes
            override = getattr(tool, "max_result_chars", None)
            if override is not None:
                cap = override
            content = _truncate_tool_result(content, cap)
            result = ToolResult(tool_call_id=call.id, name=call.name, content=content)
        except Exception as e:
            result = ToolResult(
                tool_call_id=call.id,
                name=call.name,
                content=f"TOOL CRASH: {type(e).__name__}: {e}",
                is_error=True,
            )

        # Post-tool hook (advisory only).
        try:
            self.hooks.after(call.name, call.arguments, result.content, result.is_error)
        except Exception as e:
            self.renderer.system(f"[after-hook crashed: {type(e).__name__}: {e}]")
        return result

    def _estimate_tokens(self, text: str) -> int:
        return len(text) // max(1, self.options.chars_per_token) + 1

    def _conv_tokens(self) -> int:
        return sum(self._estimate_tokens(m.content or "") for m in self.conv.messages)

    def _compact_if_needed(self) -> None:
        """Keep the conversation under the context budget by shrinking OLD
        messages without changing the message graph (roles + tool_call ids stay
        intact, so the chat template never sees an orphaned call/result pair).
        Two passes over the unprotected middle: first elide tool-result bodies
        (the heaviest, least-needed once read), then truncate long old turns."""
        if not self.options.compact:
            return
        budget = self.options.max_context_tokens
        if self._conv_tokens() <= budget:
            return

        msgs = self.conv.messages
        start = 1 if msgs and msgs[0].role == "system" else 0
        tail = max(start, len(msgs) - self.options.keep_recent_messages)
        elided = 0

        # Pass 1: elide old tool-result contents.
        for m in msgs[start:tail]:
            if self._conv_tokens() <= budget:
                break
            if m.role == "tool" and m.content and not m.content.startswith("[elided"):
                if len(m.content) > 200:
                    m.content = (f"[elided {len(m.content)} chars of an earlier "
                                 f"{m.name or 'tool'} result to fit context]")
                    elided += 1

        # Pass 2: if still over, truncate old long assistant/user prose.
        if self._conv_tokens() > budget:
            for m in msgs[start:tail]:
                if self._conv_tokens() <= budget:
                    break
                if m.role in ("assistant", "user") and m.content and len(m.content) > 400:
                    m.content = m.content[:200] + f"\n…[truncated {len(m.content) - 200} chars]"

        if elided or self._conv_tokens() < budget:
            self.renderer.system(
                f"[context compacted: elided {elided} old result(s), "
                f"~{self._conv_tokens()} tokens]"
            )

    def _one_turn(self) -> None:
        """Run a single user→assistant→tools→… cycle until the assistant
        produces a tool-free message."""
        # Make sure the model sees the current cwd + plan-mode state.
        self._refresh_system_prompt()
        if self.plan_mode:
            self.renderer.system("[plan mode] destructive tools are blocked.")
        # Turn-scoped tool-call history for repeat detection. Keyed by
        # (name, canonical-args); spans every tool loop in this turn.
        call_counts: dict[tuple[str, str], int] = {}
        destructive_done: dict[tuple[str, str], str] = {}
        oom_retries = 0  # mid-turn OOM degrade-and-retry budget (max 1)
        for loop_i in range(self.options.max_tool_loops):
            self._abort_current = False
            full_text_parts: list[str] = []
            tool_calls_this_turn: list[ToolCall] = []
            parse_errors_this_turn: list[str] = []
            # Keep the prompt under the context budget before we send it.
            self._compact_if_needed()
            self.renderer.assistant_start()

            try:
                for ev in self.backend.stream(
                    self.conv,
                    self.tools.schemas(),
                    max_tokens=self.options.max_tokens_per_turn,
                ):
                    if self._abort_current:
                        self.renderer.system("[aborted by user]")
                        break
                    if ev.kind == "text":
                        full_text_parts.append(ev.text)
                        self.renderer.assistant_token(ev.text)
                    elif ev.kind == "tool_call":
                        tc = ToolCall.new(ev.tool_call["name"], ev.tool_call.get("arguments", {}))
                        tool_calls_this_turn.append(tc)
                        self.renderer.tool_call(tc.name, tc.arguments)
                    elif ev.kind == "tool_error":
                        parse_errors_this_turn.append(ev.text)
                        self.renderer.system(f"[unparseable tool call: {ev.text}]")
                    elif ev.kind == "thinking":
                        self.renderer.assistant_thinking(ev.text)
                    elif ev.kind == "thinking_start":
                        self.renderer.assistant_thinking_start()
                    elif ev.kind == "thinking_end":
                        self.renderer.assistant_thinking_end()
                    elif ev.kind == "end":
                        break
            except Exception as e:
                from bayou.runtime_safety import OOMError
                # OOM recovery: rather than just ending the turn, shrink the
                # context budget (less KV cache + smaller activations), drop the
                # KV cache, compact, and RETRY the turn once. Most mid-run OOMs
                # are from KV growth on a long turn — a smaller budget clears it.
                if (isinstance(e, OOMError) and self.options.recover_oom
                        and oom_retries < 1):
                    oom_retries += 1
                    old_budget = self.options.max_context_tokens
                    self.options.max_context_tokens = max(2000, old_budget // 2)
                    if hasattr(self.backend, "reset_cache"):
                        try: self.backend.reset_cache()
                        except Exception: pass
                    self._compact_if_needed()
                    self.renderer.system(
                        f"[Metal OOM — recovering: context budget {old_budget}→"
                        f"{self.options.max_context_tokens} tokens, KV cache "
                        f"dropped, retrying once]"
                    )
                    continue
                if isinstance(e, OOMError):
                    self.renderer.system(
                        "[Metal ran out of memory mid-turn]\n"
                        "  KV cache has been dropped. Try one of:\n"
                        "  • shorten the prompt or /clear to reset history\n"
                        "  • exit and run `sudo purge` to flush inactive pages\n"
                        "  • exit and restart with --cap 2 (or smaller)\n"
                        "  • swap to a smaller --model (e.g. ~/.cache/moss_qwen9b_model)"
                    )
                else:
                    self.renderer.system(f"[backend error: {type(e).__name__}: {e}]")
                return
            finally:
                self.renderer.assistant_end()

            # User aborted mid-generation: keep the partial text, but do NOT
            # execute tool calls parsed before the abort — the user pressed
            # Ctrl-C to STOP, not to run a half-formed action. We also drop the
            # parsed calls from the recorded message so we don't leave an
            # assistant turn with tool_calls but no matching results (which
            # would corrupt the next prompt's chat-template rendering).
            if self._abort_current and self.options.abort_skips_pending_tools:
                self.conv.add_assistant("".join(full_text_parts))
                return

            full_text = "".join(full_text_parts)
            self.conv.add_assistant(full_text, tool_calls=tool_calls_this_turn)

            # Phase 1 (decide): per call, either precompute a guard result
            # (repeat/skip) or queue it for execution. No I/O here.
            looping = False
            keys = [(_canon_args(tc.arguments), tc.name) for tc in tool_calls_this_turn]
            results: list[ToolResult | None] = [None] * len(tool_calls_this_turn)
            pending: list[int] = []
            # Destructive keys queued in THIS batch — so two identical
            # state-changing calls emitted together don't both run (the Phase-3
            # destructive_done update lands too late to catch same-batch dups).
            batch_destructive: set = set()
            for idx, tc in enumerate(tool_calls_this_turn):
                key = keys[idx]
                count = call_counts.get(key, 0) + 1
                call_counts[key] = count
                if self.options.detect_repeats:
                    tool = self.tools.get(tc.name)
                    if (tool is not None and tool.is_destructive
                            and (key in destructive_done or key in batch_destructive)):
                        results[idx] = ToolResult(
                            tool_call_id=tc.id, name=tc.name, is_error=True,
                            content=(
                                f"SKIPPED: an identical {tc.name} call already ran "
                                f"successfully this turn; not repeating a state-changing "
                                f"action. Use the earlier result or change the arguments."
                            ),
                        )
                        continue
                    if count > self.options.max_identical_calls:
                        results[idx] = ToolResult(
                            tool_call_id=tc.id, name=tc.name, is_error=True,
                            content=(
                                f"REPEATED CALL: you've issued this exact {tc.name} call "
                                f"{count} times and the result isn't changing. Stop "
                                f"repeating it — use the previous result, or try a "
                                f"different approach/arguments."
                            ),
                        )
                        looping = True
                        continue
                    if tool is not None and tool.is_destructive:
                        batch_destructive.add(key)
                pending.append(idx)

            # Phase 2 (execute): run side-effect-free calls concurrently when
            # there's more than one and ALL pending calls are parallel-safe.
            # Anything destructive / unknown / mixed falls back to serial, so
            # ordering and the approval gate stay deterministic.
            par = (
                self.options.parallel_tools and len(pending) > 1 and
                all(getattr(self.tools.get(tool_calls_this_turn[i].name), "parallel_safe", False)
                    for i in pending)
            )
            if par:
                import concurrent.futures as _cf
                with _cf.ThreadPoolExecutor(max_workers=min(8, len(pending))) as ex:
                    fut_idx = {ex.submit(self._execute_tool_call, tool_calls_this_turn[i]): i
                               for i in pending}
                    for fut in _cf.as_completed(fut_idx):
                        results[fut_idx[fut]] = fut.result()
            else:
                for i in pending:
                    results[i] = self._execute_tool_call(tool_calls_this_turn[i])

            # Phase 3 (finalize): record results in the model's original order.
            for idx, tc in enumerate(tool_calls_this_turn):
                result = results[idx]
                tool = self.tools.get(tc.name)
                if not result.is_error and tool is not None and tool.is_destructive:
                    destructive_done[keys[idx]] = result.content
                self.renderer.tool_result(
                    tc.name, result.content, is_error=result.is_error, tool_args=tc.arguments
                )
                self.conv.add_tool_result(result)

            if looping:
                self.renderer.system(
                    "[stopping turn: model repeated an identical tool call past "
                    "the limit. type a follow-up to continue]"
                )
                return

            # A malformed <tool_call> the parser couldn't decode: feed it back
            # so the model can re-issue it correctly, and keep looping. Without
            # this the turn would silently end — the model "called a tool",
            # got nothing, and the user gets no answer.
            if parse_errors_this_turn and self.options.recover_parse_errors:
                self.conv.add_user(_parse_error_feedback(parse_errors_this_turn))
                continue

            if not tool_calls_this_turn:
                return  # assistant gave a pure-text answer; turn complete.

        self.renderer.system(
            f"[hit max_tool_loops={self.options.max_tool_loops}; "
            f"stopping to avoid runaway. type next prompt to continue]"
        )

    def _handle_slash(self, line: str) -> bool:
        """If `line` starts with '/', dispatch to the command registry.
        Returns True if it was a command (caller should skip model send)."""
        if not line.startswith("/"):
            return False
        body = line[1:].lstrip()
        if not body:
            return False
        name, _, arg = body.partition(" ")
        cmd = self._commands.get(name)
        if cmd is None:
            self.renderer.system(f"unknown command: /{name} (try /help)")
            return True
        try:
            out = cmd.execute(self, arg)
        except Exception as e:
            self.renderer.system(f"command /{name} crashed: {type(e).__name__}: {e}")
            return True
        if out:
            self.renderer.system(out)
        return True

    def run(self) -> int:
        self.renderer.system(
            f"bayou — /help for commands. autosave: {self._session_path}"
        )
        try:
            while True:
                # Surface any scheduled reminders that came due since the last
                # prompt cycle. They show as system notes; the user can then
                # type a follow-up prompt that references them.
                fired = self.scheduler.drain_fired()
                for item in fired:
                    self.renderer.system(f"⏰ scheduled #{item.id}: {item.message}")

                user = self._read_user_input()
                if user is None:
                    self.renderer.system("goodbye.")
                    return 0
                if not user:
                    continue
                pre_conv_id = id(self.conv)
                pre_backend_id = id(self.backend)
                if self._handle_slash(user):
                    # If the command replaced self.conv (clear / load), reset
                    # the autosave writer so a fresh session file gets used,
                    # and invalidate the KV cache since the conversation
                    # diverged from what's cached.
                    if id(self.conv) != pre_conv_id:
                        if self._session_writer:
                            self._session_writer.close()
                            self._session_writer = None
                        self._session_id = new_session_id()
                        self._session_path = SESSIONS_DIR / f"auto-{self._session_id}.jsonl"
                        self._persisted_count = 0
                        if hasattr(self.backend, "reset_cache"):
                            self.backend.reset_cache()
                    # If /model swapped the backend, the new backend's cache
                    # is already empty by construction — no action needed.
                    #
                    # /ask sets _pending_user_message so we fall through into
                    # the chat-send branch with the rendered RAG prompt rather
                    # than waiting for another user keystroke.
                    pending = getattr(self, "_pending_user_message", None)
                    if pending is None:
                        continue
                    self._pending_user_message = None
                    user = pending
                # Deterministic backstop: if the user's prompt matches any
                # high-confidence tool-use trigger (time-sensitive language,
                # file-content language, system-state language), prepend a
                # one-line hint so the model is more likely to call the
                # right tool instead of answering from internal knowledge.
                hint = hint_for(user)
                if hint:
                    self.conv.add_user(f"[hint] {hint}\n\n{user}")
                else:
                    self.conv.add_user(user)
                self._one_turn()
                self._autosave_new_messages()
                # After the first successful turn of the session, persist
                # the KV cache to disk so future bayou launches with the
                # same system+tools prefix can skip the cold prefill.
                if not getattr(self, "_kv_persist_attempted", False):
                    self._kv_persist_attempted = True
                    if hasattr(self.backend, "save_persistent_cache"):
                        try:
                            self.backend.save_persistent_cache()
                        except Exception as e:
                            self.renderer.system(
                                f"[kv-cache save failed: {type(e).__name__}: {e}]"
                            )
        finally:
            if self._session_writer:
                self._session_writer.close()
            try:
                self.scheduler.stop()
            except Exception:
                pass
