"""/compact — summarize older turns to free up context.

Replaces all-but-the-last-N message pairs with a single condensed
assistant turn that captures decisions, file paths, and pending work.
The recent N turns are kept verbatim (they carry the active task state).
"""

from __future__ import annotations

from bayou.commands.registry import SlashCommand
from bayou.conversation import Conversation, Message


KEEP_RECENT_PAIRS = 4  # last 4 user+assistant exchanges kept verbatim


COMPACT_SYSTEM_PROMPT = (
    "You are a session-compactor. The conversation below is a software-engineering "
    "session between a user and an AI agent (with tool calls). Produce a CONCISE "
    "summary (under 400 words) that captures: \n"
    "1. What the user wants overall, in one sentence.\n"
    "2. What's been built/changed so far (file paths matter).\n"
    "3. What's currently broken or pending.\n"
    "4. Any key decisions or constraints to remember.\n"
    "Format as a short markdown bulleted list. Do not include code blocks. "
    "Do not emit any tool calls in the summary."
)


def _run(app, arg: str) -> str | None:
    msgs = app.conv.messages
    # Keep system + recent.
    sys_msgs = [m for m in msgs if m.role == "system"]
    body = [m for m in msgs if m.role != "system"]

    # Identify recent-N user messages and keep from there.
    user_idxs = [i for i, m in enumerate(body) if m.role == "user"]
    if len(user_idxs) <= KEEP_RECENT_PAIRS:
        return f"only {len(user_idxs)} user turn(s); nothing to compact (need > {KEEP_RECENT_PAIRS})"

    cutoff = user_idxs[-KEEP_RECENT_PAIRS]
    old = body[:cutoff]
    recent = body[cutoff:]

    # Build a transcript text of `old` to hand to the model.
    transcript_lines = []
    for m in old:
        if m.role == "user":
            transcript_lines.append(f"USER: {m.content}")
        elif m.role == "assistant":
            tcs = ", ".join(f"{tc.name}(…)" for tc in m.tool_calls)
            line = f"ASSISTANT: {m.content}"
            if tcs:
                line += f"  [tool_calls: {tcs}]"
            transcript_lines.append(line)
        elif m.role == "tool":
            transcript_lines.append(f"TOOL({m.name}): {m.content[:400]}")
    transcript = "\n".join(transcript_lines)

    app.renderer.system(
        f"compacting {len(old)} older messages → summary (keeping last {KEEP_RECENT_PAIRS} turns) ..."
    )

    # Drive the backend with a one-shot summary request. We use a side
    # Conversation so we don't mix into the user's session.
    summarizer = Conversation(system=COMPACT_SYSTEM_PROMPT)
    summarizer.add_user(transcript)
    parts: list[str] = []
    try:
        for ev in app.backend.stream(summarizer, [], max_tokens=600):
            if ev.kind == "text":
                parts.append(ev.text)
            elif ev.kind == "end":
                break
    except Exception as e:
        return f"ERROR: compact failed: {type(e).__name__}: {e}"
    summary = "".join(parts).strip()
    if not summary:
        return "ERROR: model returned empty summary; aborting compact"

    # Rebuild conversation: [system, assistant-summary-as-pseudo-context, ...recent]
    new = Conversation(system=app.options.system_prompt)
    new.messages.append(
        Message(
            role="user",
            content=(
                "[CONTEXT SUMMARY OF EARLIER WORK — these are the highlights, "
                "the detailed exchange has been compacted to save tokens]\n\n"
                + summary
            ),
        )
    )
    new.messages.append(
        Message(role="assistant", content="Acknowledged — I have the summary; continuing.")
    )
    for m in recent:
        new.messages.append(m)
    app.conv = new
    return (
        f"compacted {len(old)} messages → summary "
        f"({len(summary)} chars). conv now has {len(new.messages)} messages."
    )


COMPACT = SlashCommand(
    name="compact",
    description="Summarize older turns to free context (keeps last 4 user turns).",
    execute=_run,
)
