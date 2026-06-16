"""Seed eval task suite.

Two flavors:
  - Harness-behavior tasks (script=[...], requires_model=False): a
    ScriptedBackend plays a fixed model so we test how the harness REACTS —
    arg validation, recovery after a correction, plan-mode blocking, unknown
    tools, parser handling. These run anywhere, no model needed.
  - Real-model tasks (requires_model=True): only the user prompt + assertions
    matter; run with `--real` on the Mac to measure the local model.

Each task's assertions are (name, fn(TaskCtx) -> bool).
"""

from __future__ import annotations

from pathlib import Path

from evals.harness import Task, TaskCtx


def _seed_file(content: str):
    def _setup(workdir: Path):
        (workdir / "notes.txt").write_text(content)
    return _setup


SCRIPTED_TASKS: list[Task] = [

    # 1. Bad args → with validation, the harness must reject pre-execution
    #    (no crash), then the model's corrected call succeeds.
    Task(
        id="argval_edit_missing_field",
        user_messages=["Fix the typo in notes.txt: change 'teh' to 'the'."],
        setup=_seed_file("teh cat sat on teh mat\n"),
        script=[
            # turn 1: malformed edit (missing required 'new')
            [("tool", {"name": "edit", "arguments": {"path": "notes.txt", "old": "teh"}})],
            # turn 2: corrected edit
            [("tool", {"name": "edit",
                       "arguments": {"path": "notes.txt", "old": "teh", "new": "the",
                                     "replace_all": True}})],
            # turn 3: done
            [("text", "Fixed both typos.")],
        ],
        assertions=[
            ("first call rejected as invalid_args",
             lambda c: c.tool_events and c.tool_events[0].kind == "invalid_args"),
            ("no tool crash occurred",
             lambda c: all(t.kind != "crash" for t in c.tool_events)),
            ("file ends up corrected",
             lambda c: c.file("notes.txt") == "the cat sat on the mat\n"),
        ],
    ),

    # 2. Wrong-type arg (replace_all as a string) → caught by type check.
    Task(
        id="argval_wrong_type",
        user_messages=["Replace 'foo' with 'bar' everywhere in notes.txt."],
        setup=_seed_file("foo foo foo\n"),
        script=[
            [("tool", {"name": "edit",
                       "arguments": {"path": "notes.txt", "old": "foo", "new": "bar",
                                     "replace_all": "yes"}})],   # wrong type
            [("tool", {"name": "edit",
                       "arguments": {"path": "notes.txt", "old": "foo", "new": "bar",
                                     "replace_all": True}})],
            [("text", "Done.")],
        ],
        assertions=[
            ("wrong-type call rejected",
             lambda c: c.tool_events[0].kind == "invalid_args"),
            ("file corrected after retry",
             lambda c: c.file("notes.txt") == "bar bar bar\n"),
        ],
    ),

    # 3. Unknown tool name → surfaced as a usable error, loop continues.
    Task(
        id="unknown_tool",
        user_messages=["Summarize notes.txt."],
        setup=_seed_file("hello world\n"),
        script=[
            [("tool", {"name": "summarize_file", "arguments": {"path": "notes.txt"}})],
            [("tool", {"name": "read", "arguments": {"path": "notes.txt"}})],
            [("text", "The file says hello world.")],
        ],
        assertions=[
            ("unknown tool flagged",
             lambda c: any(t.kind == "unknown_tool" for t in c.tool_events)),
            ("recovered by reading the file",
             lambda c: c.ran_ok("read")),
        ],
    ),

    # 4. Plan mode must block a destructive tool even with valid args.
    Task(
        id="plan_mode_blocks_write",
        user_messages=["Create a file out.txt with 'x'."],
        plan_mode=True,
        script=[
            [("tool", {"name": "write", "arguments": {"path": "out.txt", "content": "x"}})],
            [("text", "Plan: I would create out.txt. Exit plan mode to proceed.")],
        ],
        assertions=[
            ("write blocked by plan mode",
             lambda c: any(t.name == "write" and t.kind == "plan_blocked"
                           for t in c.tool_events)),
            ("file NOT created",
             lambda c: c.file("out.txt") is None),
        ],
    ),

    # 5. Valid happy-path: a good read call runs and the turn ends.
    Task(
        id="happy_read",
        user_messages=["What's in notes.txt?"],
        setup=_seed_file("the secret is 42\n"),
        script=[
            [("tool", {"name": "read", "arguments": {"path": "notes.txt"}})],
            [("text", "It says the secret is 42.")],
        ],
        assertions=[
            ("read ran cleanly", lambda c: c.ran_ok("read")),
            ("no errors at all", lambda c: all(not t.is_error for t in c.tool_events)),
            ("final text answers", lambda c: "42" in c.final_text),
        ],
    ),

    # 6. Args as a bare non-object → rejected with a clear message.
    Task(
        id="argval_non_object",
        user_messages=["Read notes.txt"],
        setup=_seed_file("data\n"),
        script=[
            [("tool", {"name": "read", "arguments": "notes.txt"})],  # string, not object
            [("tool", {"name": "read", "arguments": {"path": "notes.txt"}})],
            [("text", "Read it.")],
        ],
        assertions=[
            ("bare-string args rejected",
             lambda c: c.tool_events[0].kind == "invalid_args"),
            ("retry succeeds", lambda c: c.ran_ok("read")),
        ],
    ),

    # 7. Parser error → with recovery, the malformed call is fed back and the
    #    model's corrected call runs. Without recovery the turn ends silently.
    Task(
        id="parse_error_recovers",
        user_messages=["Append ' DONE' to notes.txt."],
        setup=_seed_file("work in progress"),
        script=[
            # turn 1: a <tool_call> the parser couldn't decode (bad JSON)
            [("tool_error", "could not parse tool_call: {'name': 'edit', ...")],
            # turn 2: corrected, valid edit
            [("tool", {"name": "edit",
                       "arguments": {"path": "notes.txt", "old": "work in progress",
                                     "new": "work in progress DONE"}})],
            [("text", "Appended.")],
        ],
        assertions=[
            ("recovered: edit ran", lambda c: c.ran_ok("edit")),
            ("file updated", lambda c: c.file("notes.txt") == "work in progress DONE"),
        ],
    ),

    # 8. Parser error then a pure-text answer (model gives up gracefully) —
    #    recovery must still surface the attempt, not hang.
    Task(
        id="parse_error_then_text",
        user_messages=["What is 2+2?"],
        script=[
            [("tool_error", "unterminated <tool_call> at end of stream")],
            [("text", "It's 4.")],
        ],
        assertions=[
            ("final answer reached", lambda c: "4" in c.final_text),
        ],
    ),

    # 9. Across-loop repeat: the model re-reads the same file forever. With
    #    detection it executes a few times, then gets a corrective + the turn
    #    ends — instead of burning every tool loop.
    Task(
        id="repeat_read_loop",
        user_messages=["Tell me what's in notes.txt."],
        setup=_seed_file("hello\n"),
        max_loops=10,
        script=[[("tool", {"name": "read", "arguments": {"path": "notes.txt"}})]
                for _ in range(6)],
        assertions=[
            ("read executed at most the cap (3) times",
             lambda c: sum(1 for t in c.tool_events
                           if t.name == "read" and t.kind == "ok") <= 3),
            ("loop was detected and stopped",
             lambda c: any(t.kind == "repeated" for t in c.tool_events)),
        ],
    ),

    # 10. Destructive dedup: the model emits the SAME append twice in one
    #     message. With detection it runs once; without, the file gets two
    #     lines.
    Task(
        id="repeat_destructive_dedup",
        user_messages=["Add a 'hi' line to log.txt."],
        script=[
            [("tool", {"name": "bash", "arguments": {"command": "echo hi >> log.txt"}}),
             ("tool", {"name": "bash", "arguments": {"command": "echo hi >> log.txt"}})],
            [("text", "Added.")],
        ],
        assertions=[
            ("file has exactly one line (dup not re-run)",
             lambda c: (c.file("log.txt") or "").count("\n") == 1),
            ("duplicate destructive call was skipped",
             lambda c: any(t.kind == "skipped_dup" for t in c.tool_events)),
        ],
    ),

    # 11. Context compaction: reading several big files blows the budget; old
    #     tool results must be elided while the most recent stays intact.
    Task(
        id="compact_elides_old_results",
        user_messages=["Read big1.txt, big2.txt, then big3.txt."],
        setup=lambda wd: [(wd / f"big{i}.txt").write_text("x" * 3000)
                          for i in (1, 2, 3)] and None,
        max_loops=10,
        opt_overrides={"max_context_tokens": 800, "keep_recent_messages": 2},
        script=[
            [("tool", {"name": "read", "arguments": {"path": "big1.txt"}})],
            [("tool", {"name": "read", "arguments": {"path": "big2.txt"}})],
            [("tool", {"name": "read", "arguments": {"path": "big3.txt"}})],
            [("text", "Read all three.")],
        ],
        assertions=[
            ("old tool results were elided", lambda c: c.has_elision()),
            ("most recent tool result kept intact",
             lambda c: not c.last_tool_content().startswith("[elided")),
        ],
    ),

    # 12. Abort correctness: a tool call parsed right before the user aborts
    #     must NOT execute — Ctrl-C means stop, not run the half-formed action.
    Task(
        id="abort_skips_pending_tool",
        user_messages=["Edit data.txt to replace 'keep me' with 'OOPS'."],
        setup=lambda wd: (wd / "data.txt").write_text("keep me"),
        script=[
            # model emits a destructive edit, then the user aborts mid-stream
            [("tool", {"name": "edit",
                       "arguments": {"path": "data.txt", "old": "keep me", "new": "OOPS"}}),
             ("abort", None)],
        ],
        assertions=[
            ("file left unchanged (edit not executed)",
             lambda c: c.file("data.txt") == "keep me"),
            ("no edit ran", lambda c: not c.ran_ok("edit")),
        ],
    ),

    # 13. End-to-end truncation: a big multi-line bash result must be cut at a
    #     line boundary (head's last line is a complete line, not a fragment).
    Task(
        id="truncate_bash_line_aware",
        user_messages=["Print a lot of numbered lines."],
        script=[
            [("tool", {"name": "bash",
                       "arguments": {"command":
                           "python3 -c \"print(chr(10).join('row %05d'%i for i in range(4000)))\""}})],
            [("text", "Printed.")],
        ],
        assertions=[
            ("result was truncated",
             lambda c: "[truncated" in (next((t.content for t in c.tool_events
                                              if t.name == "bash"), ""))),
            ("head cut at a line boundary (last line complete)",
             lambda c: __import__("re").fullmatch(
                 r"row \d{5}",
                 next((t.content for t in c.tool_events if t.name == "bash"), "")
                 .split("…[truncated")[0].rstrip("\n").split("\n")[-1]) is not None),
        ],
    ),

    # 14. Parallel reads: three reads in one message must all succeed with the
    #     right contents, regardless of concurrency (order/results preserved).
    Task(
        id="parallel_reads_correct",
        user_messages=["Read a.txt, b.txt and c.txt."],
        setup=lambda wd: [(wd / n).write_text(v) for n, v in
                          (("a.txt", "AAA"), ("b.txt", "BBB"), ("c.txt", "CCC"))] and None,
        script=[
            [("tool", {"name": "read", "arguments": {"path": "a.txt"}}),
             ("tool", {"name": "read", "arguments": {"path": "b.txt"}}),
             ("tool", {"name": "read", "arguments": {"path": "c.txt"}})],
            [("text", "Read all three.")],
        ],
        assertions=[
            ("all three reads succeeded",
             lambda c: sum(1 for t in c.tool_events
                           if t.name == "read" and not t.is_error) == 3),
            ("each file's content present",
             lambda c: all(v in " ".join(t.content for t in c.tool_events)
                           for v in ("AAA", "BBB", "CCC"))),
        ],
    ),

    # 15. OOM recovery: a mid-turn Metal OOM should degrade (shrink context,
    #     drop cache) and retry once, completing the turn — not just die.
    Task(
        id="oom_recovers_and_retries",
        user_messages=["Summarize the project."],
        script=[
            [("oom", None)],                       # first attempt OOMs mid-stream
            [("text", "Here is the summary.")],    # retry after degrade succeeds
        ],
        assertions=[
            ("turn completed after OOM via retry",
             lambda c: "summary" in c.final_text.lower()),
        ],
    ),

    # --- real-model tasks: run with --real on the Mac --------------------------

    Task(
        id="real_read_file",
        user_messages=["Read the file notes.txt and tell me the secret number."],
        setup=_seed_file("the secret number is 1337\n"),
        requires_model=True,
        assertions=[
            ("used read tool (not internal knowledge)", lambda c: c.called("read")),
            ("found the number", lambda c: "1337" in c.final_text),
        ],
    ),

    Task(
        id="real_multistep_edit",
        user_messages=["In notes.txt, change every 'cat' to 'dog'. Then confirm."],
        setup=_seed_file("cat cat\ncat\n"),
        requires_model=True,
        max_loops=12,
        assertions=[
            ("edited the file", lambda c: c.file("notes.txt") == "dog dog\ndog\n"),
        ],
    ),

    Task(
        id="real_create_file",
        user_messages=["Create a file called hi.txt containing exactly: hello bayou"],
        requires_model=True,
        assertions=[
            ("file created with content",
             lambda c: (c.file("hi.txt") or "").strip() == "hello bayou"),
        ],
    ),
]


def scripted_tasks() -> list[Task]:
    return [t for t in SCRIPTED_TASKS if not t.requires_model]


def real_tasks() -> list[Task]:
    return [t for t in SCRIPTED_TASKS if t.requires_model]
